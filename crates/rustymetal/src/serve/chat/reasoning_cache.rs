//! Bounded reasoning history and template-independent rewind planning.

#[path = "reasoning_builtin.rs"]
mod builtin;
pub(super) use builtin::BuiltinHistory;
#[path = "reasoning_replay.rs"]
mod replay;
use replay::ReplayAnchor;
pub(in crate::serve) use replay::finish_turn;

use super::encode_rendered_cached;
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::serve::chat::canonicalize::inline_assistant_calls;
use crate::serve::engine::SharedScheduler;
use crate::serve::lora_set::AdapterSetKey;
use crate::serve::radix::{EngineSlot, RewindRingConfig};
use crate::serve::tools::ToolFamily;
use crate::tokenizer::Tokenizer;
use crate::tokenizer::jinja::{ChatTemplate, Value};
use crate::{Array, Error, Result};
use std::collections::{HashMap, VecDeque};
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningCachePolicy {
    Off,
    Rehydrate,
    Excise,
    #[default]
    Auto,
}

impl FromStr for ReasoningCachePolicy {
    type Err = Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "off" => Ok(Self::Off),
            "rehydrate" => Ok(Self::Rehydrate),
            "excise" => Ok(Self::Excise),
            "auto" => Ok(Self::Auto),
            _ => Err(Error::InvalidArgument(format!(
                "reasoning_cache_policy: expected off, rehydrate, excise, or auto, got {value:?}"
            ))),
        }
    }
}

const MAX_ENTRIES: usize = 64;
const MAX_BYTES: usize = 1 << 20;
type Hash = [u8; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Key {
    scope: Hash,
    prefix: Hash,
    assistant: Hash,
}

#[derive(Debug, Default)]
struct Entries {
    traces: VecDeque<(Key, String)>,
    bytes: usize,
}

#[derive(Debug, Default)]
pub(super) struct ReasoningCache(Mutex<Entries>);

pub(super) fn scope_hash(scope: &AdapterSetKey) -> Hash {
    scope.scope_hash()
}

impl ReasoningCache {
    fn contains_visible(&self, scope: Hash, assistant: Hash) -> bool {
        self.0.lock().is_ok_and(|entries| {
            entries
                .traces
                .iter()
                .any(|(key, _)| key.scope == scope && key.assistant == assistant)
        })
    }

    pub(super) fn get(&self, scope: Hash, prefix: Hash, assistant: Hash) -> Option<String> {
        let mut entries = self.0.lock().ok()?;
        let key = Key { scope, prefix, assistant };
        let index = entries
            .traces
            .iter()
            .position(|(existing, _)| *existing == key)?;
        let trace = entries.traces.remove(index)?;
        let result = trace.1.clone();
        entries.traces.push_back(trace);
        Some(result)
    }

    pub(super) fn insert(&self, scope: Hash, prefix: Hash, assistant: Hash, trace: String) {
        if trace.is_empty() || trace.len() > MAX_BYTES {
            return;
        }
        let Ok(mut entries) = self.0.lock() else {
            return;
        };
        let key = Key { scope, prefix, assistant };
        if let Some(index) = entries
            .traces
            .iter()
            .position(|(existing, _)| *existing == key)
            && let Some((_, old)) = entries.traces.remove(index)
        {
            entries.bytes -= old.len();
        }
        while entries.traces.len() >= MAX_ENTRIES || entries.bytes + trace.len() > MAX_BYTES {
            let Some((_, old)) = entries.traces.pop_front() else {
                break;
            };
            entries.bytes -= old.len();
        }
        entries.bytes += trace.len();
        entries.traces.push_back((key, trace));
    }
}

pub(super) fn prefix_hash(tokens: &[u32]) -> Hash {
    let bytes: Vec<_> = tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect();
    crate::sha256::sha256(&bytes)
}

pub(in crate::serve) fn visible_hash(
    content: &str,
    calls: impl IntoIterator<Item = (String, Json)>,
) -> Hash {
    let calls = calls
        .into_iter()
        .map(|(name, args)| {
            let args = match args {
                Json::String(ref text) => json::parse(text).unwrap_or(args),
                args => args,
            };
            Json::Array(vec![Json::String(name), args])
        })
        .collect();
    let visible = Json::Array(vec![Json::String(content.into()), Json::Array(calls)]);
    crate::sha256::sha256(visible.to_canonical_sorted_string().as_bytes())
}

pub(in crate::serve::chat) fn rewind_anchor(live_prompt: &[u32], empty_historical_turn: &[u32]) -> usize {
    live_prompt
        .iter()
        .zip(empty_historical_turn)
        .take_while(|(a, b)| a == b)
        .count()
}

pub(in crate::serve::chat) fn render_with_msgs(
    tmpl: &ChatTemplate,
    base: &HashMap<String, Value>,
    msgs: &[Value],
    add_gen_prompt: bool,
) -> Result<String> {
    let mut ctx = base.clone();
    ctx.insert("messages".into(), Value::List(msgs.to_vec()));
    if !add_gen_prompt || !ctx.contains_key("add_generation_prompt") {
        ctx.insert("add_generation_prompt".into(), Value::Bool(add_gen_prompt));
    }
    tmpl.render(ctx)
}

#[derive(Clone, Debug, Default)]
pub(in crate::serve) struct ReasoningState {
    cache: Arc<ReasoningCache>,
    default_policy: Arc<OnceLock<ReasoningCachePolicy>>,
    tool_policy: Arc<OnceLock<ReasoningCachePolicy>>,
}

impl ReasoningState {
    pub(super) fn resolve(
        &self,
        policy: ReasoningCachePolicy,
        tool_template: bool,
        tmpl: &ChatTemplate,
        base: &HashMap<String, Value>,
    ) -> ReasoningCachePolicy {
        if policy != ReasoningCachePolicy::Auto {
            return policy;
        }
        let resolved = if tool_template {
            &self.tool_policy
        } else {
            &self.default_policy
        };
        *resolved.get_or_init(|| {
            const MARKER: &str = "rustymetal-reasoning-policy-probe";
            let msgs = [
                message("user", "probe", "", Vec::new()),
                message("assistant", "answer", MARKER, Vec::new()),
                message("user", "continue", "", Vec::new()),
            ];
            match render_with_msgs(tmpl, base, &msgs, true) {
                Ok(rendered) if rendered.contains(MARKER) => ReasoningCachePolicy::Rehydrate,
                Ok(_) => ReasoningCachePolicy::Excise,
                Err(_) => ReasoningCachePolicy::Rehydrate,
            }
        })
    }

    pub(super) fn fill_history(
        &self,
        scope: &AdapterSetKey,
        tok: &Tokenizer,
        tmpl: &ChatTemplate,
        base: &HashMap<String, Value>,
        msgs: &mut [Value],
    ) {
        let scope = scope_hash(scope);
        let mut previous = Vec::new();
        for msg in msgs {
            if let Value::Map(fields) = msg
                && field(fields, "role").and_then(value_str) == Some("assistant")
                && !["reasoning_content", "reasoning", "thinking"]
                    .iter()
                    .any(|key| {
                        field(fields, key)
                            .and_then(value_str)
                            .is_some_and(|value| !value.is_empty())
                    })
            {
                let content = field(fields, "content").and_then(value_str).unwrap_or("");
                let calls = match field(fields, "tool_calls") {
                    Some(Value::List(calls)) => calls.iter().filter_map(visible_call).collect(),
                    _ => Vec::new(),
                };
                let visible = visible_hash(content, calls);
                if self.cache.contains_visible(scope, visible)
                    && let Some(prefix) = history_prefix(tok, tmpl, base, &previous)
                    && let Some(trace) = self.cache.get(scope, prefix, visible)
                {
                    for key in ["reasoning_content", "thinking"] {
                        if let Some((_, value)) = fields.iter_mut().find(|(name, _)| name == key) {
                            *value = Value::Str(trace.clone());
                        } else {
                            fields.push((key.into(), Value::Str(trace.clone())));
                        }
                    }
                }
            }
            previous.push(msg.clone());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan(
        &self,
        scope: &AdapterSetKey,
        policy: ReasoningCachePolicy,
        tok: &Tokenizer,
        tmpl: &ChatTemplate,
        base: HashMap<String, Value>,
        history: Vec<Value>,
        prompt: &[u32],
        raw_arguments: bool,
        inline_tools: Option<(ToolFamily, usize)>,
    ) -> Option<ReasoningTurn> {
        if policy == ReasoningCachePolicy::Off {
            return None;
        }
        let prefix = history_prefix(tok, tmpl, &base, &history)?;
        let anchor = if policy == ReasoningCachePolicy::Excise {
            historical_turn(tmpl, &base, &history, "", &[], raw_arguments)
                .and_then(|rendered| encode_rendered_cached(tok, &rendered).ok())
                .map(|tokens| rewind_anchor(prompt, &tokens))
        } else {
            None
        };
        let render_clean: Option<CleanTurnRender> = if anchor.is_some() {
            let template = tmpl.clone();
            let base: HashMap<String, Json> = base
                .into_iter()
                .map(|(key, value)| Some((key, json_value(&value)?)))
                .collect::<Option<_>>()?;
            let history: Vec<Json> = history.iter().map(json_value).collect::<Option<_>>()?;
            Some(Box::new(move |tok, content, calls| {
                let prior: Vec<_> = history.iter().map(Value::from_json).collect();
                let base = base
                    .iter()
                    .map(|(key, value)| (key.clone(), Value::from_json(value)))
                    .collect();
                let render = |content: &str, calls: &[ParsedToolCall], raw| {
                    historical_turn(&template, &base, &prior, content, calls, raw)
                };
                let rendered = if let Some((family, first)) = inline_tools {
                    render(
                        &inline_assistant_calls(content, calls, family, first),
                        &[],
                        raw_arguments,
                    )?
                } else {
                    let rendered = render(content, calls, raw_arguments)
                        .or_else(|| render(content, calls, !raw_arguments))?;
                    if !calls.is_empty()
                        && render(content, &[], raw_arguments).as_ref() == Some(&rendered)
                    {
                        return None;
                    }
                    rendered
                };
                encode_rendered_cached(tok, &rendered).ok()
            }))
        } else {
            None
        };
        let mut turn = ReasoningTurn::new(
            Arc::clone(&self.cache),
            scope_hash(scope),
            prefix,
            anchor,
            render_clean,
        );
        turn.inline_tools = inline_tools;
        Some(turn)
    }
}

fn historical_turn(
    tmpl: &ChatTemplate,
    base: &HashMap<String, Value>,
    prior: &[Value],
    content: &str,
    calls: &[ParsedToolCall],
    raw: bool,
) -> Option<String> {
    const USER_PROBE: &str = "rustymetal-user-continuation";
    let mut history = prior.to_vec();
    let user = message("user", USER_PROBE, "", Vec::new());
    let assistant = |thought| {
        message("assistant", content, thought, calls.iter().map(|c| jinja_call(c, raw)).collect())
    };

    // Isolate the transport framing of a trailing user message independently of the
    // assistant. A valid alternating-role template can reject two consecutive users.
    let prior_rendered = render_with_msgs(tmpl, base, prior, false).ok()?;
    let suffix = |messages: &[Value], before: &str| -> Option<String> {
        let mut after = messages.to_vec();
        after.push(user.clone());
        let after = render_with_msgs(tmpl, base, &after, false).ok()?;
        after.strip_prefix(before).filter(|s| s.contains(USER_PROBE)).map(str::to_owned)
    };
    let user_suffix = suffix(prior, &prior_rendered).or_else(|| {
        let empty = render_with_msgs(tmpl, base, &[], false).ok()?;
        suffix(&[], &empty)
    });
    history.push(assistant(""));
    history.push(user);
    let continued = render_with_msgs(tmpl, base, &history, false).ok()?;
    let clean = user_suffix.as_deref().and_then(|s| continued.strip_suffix(s)).map(str::to_owned)
        .or_else(|| {
            let last = render_with_msgs(tmpl, base, &history[..history.len() - 1], false).ok()?;
            continued.strip_prefix(&last).filter(|s| s.contains(USER_PROBE))?;
            Some(last)
        })?;
    // A continuation probe can rewrite earlier turns (e.g. Qwen's last_query_index).
    // Replaying from the resulting divergence would rewind into the active tool loop.
    if !clean.starts_with(&prior_rendered) {
        return None;
    }

    if let Some(call) = calls.last() {
        const TOOL_PROBE: &str = "rustymetal-tool-continuation";
        const THOUGHT: &str = "rustymetal-tool-reasoning";
        let mut tool = message("tool", TOOL_PROBE, "", Vec::new());
        if let Value::Map(fields) = &mut tool {
            fields.push(("tool_call_id".into(), Value::Str(call.id.clone())));
            fields.push(("name".into(), Value::Str(call.name.clone())));
        }
        let assistant_idx = history.len() - 2;
        history[assistant_idx] = assistant(THOUGHT);
        history.pop();
        history.push(tool);
        let with_thought = render_with_msgs(tmpl, base, &history, false).ok()?;
        history[assistant_idx] = assistant("");
        let without_thought = render_with_msgs(tmpl, base, &history, false).ok()?;
        if with_thought != without_thought
            || !without_thought.strip_prefix(&clean).is_some_and(|s| s.contains(TOOL_PROBE))
        {
            return None;
        }
    }
    Some(clean)
}

fn history_prefix(
    tok: &Tokenizer,
    tmpl: &ChatTemplate,
    base: &HashMap<String, Value>,
    messages: &[Value],
) -> Option<Hash> {
    let rendered = render_with_msgs(tmpl, base, messages, false).ok()?;
    Some(prefix_hash(&encode_rendered_cached(tok, &rendered).ok()?))
}

fn field<'a>(fields: &'a [(String, Value)], name: &str) -> Option<&'a Value> {
    fields
        .iter()
        .find_map(|(key, value)| (key == name).then_some(value))
}

fn value_str(value: &Value) -> Option<&str> {
    if let Value::Str(text) = value {
        Some(text)
    } else {
        None
    }
}

fn json_value(value: &Value) -> Option<Json> {
    json::parse(&value.to_json_with(None, Some((",", ":")), false).ok()?).ok()
}

fn visible_call(call: &Value) -> Option<(String, Json)> {
    let Value::Map(fields) = call else {
        return None;
    };
    let fields = match field(fields, "function") {
        Some(Value::Map(inner)) => inner,
        _ => fields,
    };
    let name = value_str(field(fields, "name")?)?.to_string();
    let args = field(fields, "arguments")?;
    let args = match args {
        Value::Str(text) => Json::String(text.clone()),
        value => json::parse(&value.to_json_with(None, Some((",", ":")), true).ok()?).ok()?,
    };
    Some((name, args))
}

fn message(role: &str, content: &str, thought: &str, calls: Vec<Value>) -> Value {
    let mut fields = vec![
        ("role".into(), Value::Str(role.into())),
        ("content".into(), Value::Str(content.into())),
    ];
    if !thought.is_empty() {
        fields.push(("reasoning_content".into(), Value::Str(thought.into())));
        fields.push(("thinking".into(), Value::Str(thought.into())));
        fields.push(("reasoning".into(), Value::Str(thought.into())));
    }
    if !calls.is_empty() {
        fields.push(("tool_calls".into(), Value::List(calls)));
    }
    Value::Map(fields)
}

use crate::serve::tools::ParsedToolCall;

type CleanTurnRender = Box<dyn Fn(&Tokenizer, &str, &[ParsedToolCall]) -> Option<Vec<u32>> + Send>;

fn jinja_call(call: &ParsedToolCall, raw_arguments: bool) -> Value {
    Value::from_json(&tool_call_json(call, raw_arguments))
}

fn tool_call_json(call: &ParsedToolCall, raw_arguments: bool) -> Json {
    let arguments = match json::parse(&call.arguments_json) {
        Ok(value) if raw_arguments => Json::String(value.to_canonical_sorted_string()),
        Ok(value) => value.canonicalized(None),
        Err(_) => Json::String(call.arguments_json.clone()),
    };
    Json::Object(vec![
        ("id".into(), Json::String(call.id.clone())),
        ("type".into(), Json::String("function".into())),
        (
            "function".into(),
            Json::Object(vec![
                ("name".into(), Json::String(call.name.clone())),
                ("arguments".into(), arguments),
            ]),
        ),
    ])
}

pub(in crate::serve) struct ReasoningTurn {
    cache: Arc<ReasoningCache>,
    scope: Hash,
    prefix: Hash,
    pub(in crate::serve) anchor: Option<usize>,
    render_clean: Option<CleanTurnRender>,
    inline_tools: Option<(ToolFamily, usize)>,
    rewind: Option<ReplayAnchor>,
    trace: String,
    content: String,
    interleaved: bool,
    tool_seen: bool,
    overflowed: bool,
}

impl ReasoningTurn {
    fn new(
        cache: Arc<ReasoningCache>,
        scope: Hash,
        prefix: Hash,
        anchor: Option<usize>,
        render_clean: Option<CleanTurnRender>,
    ) -> Self {
        Self {
            cache,
            scope,
            prefix,
            anchor,
            render_clean,
            inline_tools: None,
            rewind: None,
            trace: String::new(),
            content: String::new(),
            interleaved: false,
            tool_seen: false,
            overflowed: false,
        }
    }

    pub(in crate::serve) fn set_scope(&mut self, scope: &AdapterSetKey) {
        self.scope = scope_hash(scope);
    }

    pub(in crate::serve) fn needs_rewind_checkpoint(&self, prefill_pos: usize) -> bool {
        self.rewind.is_none() && self.anchor.is_some_and(|anchor| prefill_pos <= anchor)
    }

    pub(in crate::serve) fn observe(&mut self, reasoning: &str, content: &str, tool_call: bool) {
        if self.tool_seen && !reasoning.is_empty() {
            self.interleaved = true;
        }
        self.tool_seen |= tool_call;
        if self.trace.len() + self.content.len() + reasoning.len() + content.len() > MAX_BYTES {
            self.overflowed = true;
        }
        if !self.overflowed {
            self.trace.push_str(reasoning);
            self.content.push_str(content);
        }
    }

    pub(in crate::serve) fn remember(&self, calls: &[crate::serve::tools::ParsedToolCall]) {
        if !self.overflowed {
            let visible = if let Some((family, first)) = self.inline_tools {
                visible_hash(
                    &inline_assistant_calls(&self.content, calls, family, first),
                    [],
                )
            } else {
                visible_hash(
                    &self.content,
                    calls
                        .iter()
                        .map(|call| (call.name.clone(), Json::String(call.arguments_json.clone()))),
                )
            };
            self.cache.insert(self.scope, self.prefix, visible, self.trace.clone());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::serve) fn capture(
        &mut self,
        slot: &EngineSlot,
        tokens: &[u32],
        hidden: Option<&Array>,
        cfg: RewindRingConfig,
        sched: &SharedScheduler,
        model: &LlamaModel,
        generation_end: usize,
    ) {
        if self.anchor != Some(tokens.len())
            || self.rewind.is_some()
            || slot.shifted_keep.is_some()
            || slot.cache.is_windowed()
            || slot.cache.is_paged()
            || !cfg.is_enabled()
        {
            return;
        }
        self.rewind = ReplayAnchor::capture(slot, tokens, hidden, cfg, sched, model, generation_end).ok();
    }

    pub(in crate::serve) fn clean_tokens(
        &self,
        tok: &Tokenizer,
        calls: &[crate::serve::tools::ParsedToolCall],
    ) -> Option<Vec<u32>> {
        if self.trace.is_empty() || self.overflowed {
            return None;
        }
        if self.interleaved || self.anchor.is_none() {
            return None;
        }
        self.render_clean.as_ref()?(tok, &self.content, calls)
    }
}

#[cfg(test)]
#[path = "reasoning_cache_tests.rs"]
mod tests;
