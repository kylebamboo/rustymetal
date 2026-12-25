//! Bounded reasoning history and template-independent rewind planning.

#[path = "reasoning_builtin.rs"]
mod builtin;
pub(super) use builtin::BuiltinHistory;

use super::encode_rendered_cached;
use crate::json::{self, Json};
use crate::kvcache::KvSharedPrefix;
use crate::kvcache::rewind::{
    RingInsertOutcome, TurnCheckpoint, TurnRewindRing, capture_turn_checkpoint, hash_tokens,
    restore_checkpoint_into_cache,
};
use crate::mtp::MtpState;
use crate::serve::chat::canonicalize::inline_assistant_calls;
use crate::serve::engine::tick::EngineCtx;
use crate::serve::radix::{
    ActiveJob, EngineSlot, RadixPrefixCache, RewindRingConfig, SlotRewindRing,
};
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

impl ReasoningCache {
    fn contains_visible(&self, assistant: Hash) -> bool {
        self.0.lock().is_ok_and(|entries| {
            entries
                .traces
                .iter()
                .any(|(key, _)| key.assistant == assistant)
        })
    }

    pub(super) fn get(&self, prefix: Hash, assistant: Hash) -> Option<String> {
        let mut entries = self.0.lock().ok()?;
        let key = Key { prefix, assistant };
        let index = entries
            .traces
            .iter()
            .position(|(existing, _)| *existing == key)?;
        let trace = entries.traces.remove(index)?;
        let result = trace.1.clone();
        entries.traces.push_back(trace);
        Some(result)
    }

    pub(super) fn insert(&self, prefix: Hash, assistant: Hash, trace: String) {
        if trace.is_empty() || trace.len() > MAX_BYTES {
            return;
        }
        let Ok(mut entries) = self.0.lock() else {
            return;
        };
        let key = Key { prefix, assistant };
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

pub(super) fn rewind_anchor(live_prompt: &[u32], empty_historical_turn: &[u32]) -> usize {
    live_prompt
        .iter()
        .zip(empty_historical_turn)
        .take_while(|(a, b)| a == b)
        .count()
}

pub(super) fn render_with_msgs(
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
        tok: &Tokenizer,
        tmpl: &ChatTemplate,
        base: &HashMap<String, Value>,
        msgs: &mut [Value],
    ) {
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
                if self.cache.contains_visible(visible)
                    && let Some(prefix) = history_prefix(tok, tmpl, base, &previous)
                    && let Some(trace) = self.cache.get(prefix, visible)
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
            let mut stub = history.clone();
            stub.push(message("assistant", "", "", Vec::new()));
            render_with_msgs(tmpl, &base, &stub, false)
                .ok()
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
                    let mut history = prior.clone();
                    history.push(message(
                        "assistant",
                        content,
                        "",
                        calls.iter().map(|call| jinja_call(call, raw)).collect(),
                    ));
                    render_with_msgs(&template, &base, &history, false).ok()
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
        let mut turn = ReasoningTurn::new(Arc::clone(&self.cache), prefix, anchor, render_clean);
        turn.inline_tools = inline_tools;
        Some(turn)
    }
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
        prefix: Hash,
        anchor: Option<usize>,
        render_clean: Option<CleanTurnRender>,
    ) -> Self {
        Self {
            cache,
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
            self.cache.insert(self.prefix, visible, self.trace.clone());
        }
    }

    pub(in crate::serve) fn capture(
        &mut self,
        slot: &EngineSlot,
        tokens: &[u32],
        hidden: Option<&Array>,
        cfg: RewindRingConfig,
        slots: usize,
    ) {
        if self.anchor != Some(tokens.len())
            || self.rewind.is_some()
            || slot.shifted_keep.is_some()
            || slot.cache.config().window.is_some()
            || !cfg.is_enabled()
        {
            return;
        }
        self.rewind = ReplayAnchor::capture(slot, tokens, hidden, cfg, slots).ok();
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

/// The full-history planes retain their exact COW prefix, including the unsealed tail.
/// The turn rewind ring owns the short-lived SWA and recurrent snapshot.
struct ReplayAnchor {
    prefix: KvSharedPrefix,
    ring: TurnRewindRing,
    mtp: Option<MtpState>,
    hidden: Option<Array>,
}

impl ReplayAnchor {
    fn capture(
        slot: &EngineSlot,
        tokens: &[u32],
        hidden: Option<&Array>,
        cfg: RewindRingConfig,
        slots: usize,
    ) -> Result<Self> {
        let mut ring = TurnRewindRing::new(1, cfg.max_host_bytes / slots.max(1));
        let cache = &slot.cache;
        if cache.len() != tokens.len() {
            return Err(Error::Internal(
                "reasoning rewind anchor does not match the KV cursor".into(),
            ));
        }
        let cp = if cache.has_recurrent_state() || cache.has_swa_rings() {
            capture_turn_checkpoint(
                cache,
                tokens,
                hidden,
                cfg.arch_fingerprint,
                cfg.kv_quant_tag,
            )?
        } else {
            // For attention-only slots the COW prefix owns all KV data. The ring pins its exact
            // token/position boundary using a checkpoint with no recurrent blobs.
            let layer_count = cache.linear.len();
            let mut cp = TurnCheckpoint {
                arch_fingerprint: cfg.arch_fingerprint,
                kv_quant_tag: cfg.kv_quant_tag,
                layer_count,
                layer_mask: 0,
                token_len: tokens.len(),
                mm_pos: cache.mm_prefix(tokens.len()),
                prefix_hash: hash_tokens(tokens),
                tokens: Arc::from(tokens),
                host_bytes: 0,
                linear: vec![None; layer_count],
                qwen4_ple_conv: vec![None; layer_count],
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: vec![None; layer_count],
                mtp_last_hc: None,
            };
            cp.host_bytes = cp.compute_host_bytes();
            cp
        };
        if !matches!(
            ring.insert(Arc::new(cp), true),
            RingInsertOutcome::Inserted { .. }
        ) {
            return Err(Error::Unsupported(
                "reasoning rewind snapshot exceeds its host budget".into(),
            ));
        }
        Ok(Self {
            prefix: slot.cache.export_shared_prefix()?,
            ring,
            mtp: slot.mtp_state.clone(),
            hidden: hidden.cloned(),
        })
    }
}

pub(in crate::serve) fn finish_turn(
    ctx: &EngineCtx<'_>,
    radix: &mut RadixPrefixCache,
    slot: &mut EngineSlot,
    act: &ActiveJob,
    clock: u64,
) -> bool {
    use std::sync::atomic::Ordering;
    let Some(turn) = act
        .job
        .cache
        .reasoning
        .as_ref()
        .filter(|turn| turn.anchor.is_some())
    else {
        return false;
    };
    if act.job.cancelled.load(Ordering::Acquire) {
        return false;
    }
    let calls = act.tool_parser.completed_calls();
    let clean = if act.job.cache_prompt
        && ctx.allow_prefix_reuse
        && slot.shifted_keep.is_none()
        && ctx.kv_cfg.window.is_none()
        && act.job.media.is_empty()
    {
        turn.clean_tokens(ctx.tok, calls)
    } else {
        None
    };
    if let Some(clean) = clean
        && let Some(anchor) = turn.anchor
        && let Some(snapshot) = &turn.rewind
        && clean.len() <= ctx.sched.ctx_size
        && let Some(delta) = clean.get(anchor..)
        && act.job.prompt_tokens.get(..anchor) == Some(&clean[..anchor])
        && let Ok(mut replay) = replay_delta(ctx, slot, snapshot, anchor, delta)
        && let Ok(prefix) = replay.cache.export_shared_prefix()
    {
        let mtp = replay
            .mtp_state
            .as_ref()
            .map(|state| (state.clone(), replay.mtp_last_hc.clone()));
        radix.insert(clean.clone(), prefix, mtp, clock, &slot.lora.key);
        std::mem::swap(&mut slot.cache, &mut replay.cache);
        slot.mtp_state = replay.mtp_state;
        slot.mtp_last_hc = replay.mtp_last_hc;
        if let (Some(draft), Some(state)) = (ctx.spec.draft, slot.draft.as_mut()) {
            state.reset(draft, act.job.req_id);
        }
        slot.cached_tokens = clean;
        let freed = slot
            .rewind_ring
            .prune_after_rewind(&slot.cached_tokens, anchor);
        ctx.sched.metrics.sub_rewind_bytes(freed as u64);
        slot.system_anchor = None;
        slot.shared_anchor = None;
        slot.body_anchor = None;
        slot.prompt_anchor = None;
        return true;
    }
    turn.remember(calls);
    false
}

fn replay_delta(
    ctx: &EngineCtx<'_>,
    slot: &EngineSlot,
    snapshot: &ReplayAnchor,
    anchor: usize,
    delta: &[u32],
) -> Result<EngineSlot> {
    let mut cache = ctx.model.new_cache_with(ctx.kv_cfg)?;
    cache.set_radix_owner_id(ctx.sched.radix_owner_id());
    cache.import_shared_prefix(&snapshot.prefix)?;
    let cp = snapshot
        .ring
        .pinned_anchor()
        .ok_or_else(|| Error::Internal("reasoning rewind anchor is missing".into()))?;
    restore_checkpoint_into_cache(
        &mut cache,
        cp,
        ctx.rewind_ring.arch_fingerprint,
        ctx.rewind_ring.kv_quant_tag,
        ctx.model.device,
    )
    .map_err(|err| Error::Internal(format!("reasoning rewind snapshot rejected: {err:?}")))?;
    let sidecar = ctx.spec.sidecar.is_some();
    cache.set_mtp_capture(snapshot.mtp.is_some() || sidecar);
    let mut replay = EngineSlot {
        id: slot.id,
        cache,
        mtp_state: snapshot.mtp.clone(),
        mtp_last_hc: snapshot.hidden.clone(),
        draft: None,
        cached_tokens: Vec::new(),
        system_anchor: None,
        shared_anchor: None,
        body_anchor: None,
        prompt_anchor: None,
        last_used: 0,
        active: None,
        shifted_keep: None,
        lora: slot.lora.clone(),
        cache_gen: slot.cache_gen,
        rewind_ring: SlotRewindRing::new(slot.id, RewindRingConfig::default()),
    };
    let _lora = slot.lora.override_guard();
    let mut position = anchor;
    for chunk in delta.chunks(ctx.chunk_policy.prefill_chunk.max(1)) {
        ctx.model.forward(chunk, &mut replay.cache, true)?;
        let hidden = replay.cache.take_mtp_hidden();
        replay.mtp_last_hc = if sidecar {
            crate::serve::spec_sidecar::last_hidden(hidden, ctx.model.config.hidden_size, None)?
        } else {
            crate::serve::batch_prefill::advance_prefill_mtp(
                ctx.model,
                ctx.model.mtp_head(),
                &mut replay,
                position,
                chunk,
                hidden,
            )?
        };
        let mut roots = replay.cache.arrays();
        roots.extend(replay.mtp_state.iter().flat_map(MtpState::arrays));
        roots.extend(replay.mtp_last_hc.iter());
        crate::eval(&roots)?;
        position += chunk.len();
    }
    Ok(replay)
}
