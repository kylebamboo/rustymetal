//! OpenAI Responses API (`POST /v1/responses` and `POST /v1/responses/input_tokens`).
//!
//! A Responses request is translated into the equivalent Chat Completions body
//! ([`translate_request`]) and then goes through the exact same parameter parsing, chat
//! rendering (Jinja or built-in, incl. native tool-call history), tool grammar and engine
//! submission as `/v1/chat/completions`. Only the response shape (typed output items, typed SSE
//! events) is specific to this module; see [`output`].

mod output;
pub(super) mod store;

use super::audio_parts;
use super::chat::{AudioParts, EncodedChat, thinking_disabled_with_defaults};
use super::engine::{GenerationCache, GenerationJob, JobEvent, SharedScheduler};
use super::radix::prefix_diag::AdmissionEvents;
use super::http::{HttpRequest, begin_sse_with_headers, write_json, write_json_with_headers};
use super::params::{ParsedGenOpts, parse_gen_opts};
use super::sampling::SamplingContext;
use super::{parse_json_body, tools};
use crate::grammar::{Grammar, GrammarActivation};
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use output::{Assembler, RespMeta, Usage};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};

type HttpErr = (u16, &'static str, String);

fn bad(m: impl Into<String>) -> HttpErr {
    (400, "invalid_request_error", m.into())
}

fn obj(entries: Vec<(&str, Json)>) -> Json {
    Json::Object(entries.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

fn jstr(s: &str) -> Json {
    Json::String(s.to_string())
}

const AUDIO_STORE_ERROR: &str = "audio input on /v1/responses requires store:false and no previous_response_id";
const AUDIO_OUTPUT_ERROR: &str = "audio input in function_call_output is not supported";

fn input_items(root: &Json) -> &[Json] {
    root.get("input").and_then(Json::as_array).unwrap_or(&[])
}

fn has_audio_output(items: &[Json]) -> bool {
    items.iter().any(|item| {
        item.get("type").and_then(Json::as_str) == Some("function_call_output")
            && item.get("output").and_then(Json::as_array).is_some_and(audio_parts::contains_audio)
    })
}

fn audio_count(items: &[Json]) -> usize {
    audio_parts::count_parts(items.iter()
        .filter(|item| item.get("type").and_then(Json::as_str).unwrap_or("message") == "message")
        .flat_map(audio_parts::content_parts))
}

/// Request keys consumed by the translation (never copied verbatim into the chat body).
const CONSUMED_KEYS: &[&str] = &[
    "input",
    "previous_response_id",
    "store",
    "instructions",
    "text",
    "reasoning",
    "max_output_tokens",
    "tools",
    "tool_choice",
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "n_predict",
    "response_format",
    "stream_options",
    "kv_spill_escalate_exact",
];

/// Text of a `reasoning` input item (`content[].text`, falling back to `summary[].text`).
fn reasoning_item_text(item: &Json) -> String {
    let collect = |key: &str| -> String {
        item.get(key)
            .and_then(Json::as_array)
            .map(|parts| parts.iter().filter_map(|p| p.get("text").and_then(Json::as_str)).collect())
            .unwrap_or_default()
    };
    let content = collect("content");
    if content.is_empty() { collect("summary") } else { content }
}

fn str_field<'a>(item: &'a Json, i: usize, k: &str) -> Result<&'a str, HttpErr> {
    item.get(k).and_then(Json::as_str).ok_or_else(|| bad(format!("input[{i}] missing string {k:?}")))
}

/// Append a tool call to the trailing assistant message, or start a new assistant message.
fn push_tool_call(messages: &mut Vec<Json>, call: Json, pending_reasoning: &mut String) {
    if pending_reasoning.is_empty()
        && let Some(Json::Object(last)) = messages.last_mut()
        && last.iter().any(|(k, v)| k == "role" && v.as_str() == Some("assistant"))
    {
        if let Some((_, Json::Array(calls))) = last.iter_mut().find(|(k, _)| k == "tool_calls") {
            calls.push(call);
        } else {
            last.push(("tool_calls".into(), Json::Array(vec![call])));
        }
        return;
    }
    let mut m = vec![("role", jstr("assistant")), ("content", jstr(""))];
    if !pending_reasoning.is_empty() {
        m.push(("reasoning_content", Json::String(std::mem::take(pending_reasoning))));
    }
    m.push(("tool_calls", Json::Array(vec![call])));
    messages.push(obj(m));
}

/// Convert `input` (+ `instructions`) into an OpenAI chat `messages` array.
fn translate_input(root: &Json) -> Result<Vec<Json>, HttpErr> {
    let mut messages = Vec::new();
    match root.get("instructions").filter(|v| !v.is_null()) {
        None => {}
        Some(Json::String(s)) => messages.push(obj(vec![("role", jstr("system")), ("content", jstr(s))])),
        Some(_) => return Err(bad("\"instructions\" must be a string")),
    }
    let items = match root.get("input").filter(|v| !v.is_null()) {
        None => return Err(bad("missing \"input\" field")),
        Some(Json::String(s)) => {
            messages.push(obj(vec![("role", jstr("user")), ("content", jstr(s))]));
            return Ok(messages);
        }
        Some(Json::Array(items)) if !items.is_empty() => items,
        Some(Json::Array(_)) => return Err(bad("\"input\" array must not be empty")),
        Some(_) => return Err(bad("\"input\" must be a string or an array of items")),
    };
    let mut pending_reasoning = String::new();
    for (i, item) in items.iter().enumerate() {
        if !matches!(item, Json::Object(_)) {
            return Err(bad(format!("input[{i}] must be an object")));
        }
        let str_field = |k: &str| str_field(item, i, k);
        let ty = item.get("type").and_then(Json::as_str).unwrap_or("message");
        match ty {
            "message" => {
                let role = str_field("role")?;
                if !matches!(role, "user" | "system" | "developer" | "assistant") {
                    return Err(bad(format!("input[{i}] unsupported role {role:?}")));
                }
                let content = match item.get("content") {
                    Some(c @ (Json::String(_) | Json::Array(_))) => c.clone(),
                    _ => return Err(bad(format!("input[{i}].content must be a string or an array of parts"))),
                };
                let mut m = vec![("role", jstr(role)), ("content", content)];
                if role == "assistant" && !pending_reasoning.is_empty() {
                    m.push(("reasoning_content", Json::String(std::mem::take(&mut pending_reasoning))));
                }
                messages.push(obj(m));
            }
            "function_call" => {
                let call_id = str_field("call_id")?;
                let name = str_field("name")?;
                let arguments = match item.get("arguments") {
                    Some(Json::String(s)) => s.clone(),
                    Some(Json::Object(_)) => item.get("arguments").map(Json::to_json).unwrap_or_default(),
                    _ => return Err(bad(format!("input[{i}] missing string \"arguments\""))),
                };
                let call = obj(vec![
                    ("id", jstr(call_id)),
                    ("type", jstr("function")),
                    ("function", obj(vec![("name", jstr(name)), ("arguments", Json::String(arguments))])),
                ]);
                push_tool_call(&mut messages, call, &mut pending_reasoning);
            }
            "function_call_output" => {
                let call_id = str_field("call_id")?;
                let output = match item.get("output") {
                    Some(o @ (Json::String(_) | Json::Array(_))) => o.clone(),
                    _ => return Err(bad(format!("input[{i}].output must be a string or an array of parts"))),
                };
                messages.push(obj(vec![
                    ("role", jstr("tool")),
                    ("tool_call_id", jstr(call_id)),
                    ("content", output),
                ]));
            }
            "reasoning" => pending_reasoning.push_str(&reasoning_item_text(item)),
            other => return Err(bad(format!("input[{i}] unsupported item type {other:?}"))),
        }
    }
    Ok(messages)
}

/// Responses flat function tools -> chat `{"type":"function","function":{...}}` tools.
fn translate_tools(root: &Json) -> Result<Option<Json>, HttpErr> {
    let Some(t) = root.get("tools").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let arr = t.as_array().ok_or_else(|| bad("\"tools\" must be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, tool) in arr.iter().enumerate() {
        let ty = tool.get("type").and_then(Json::as_str).unwrap_or("function");
        if ty != "function" {
            return Err(bad(format!("tools[{i}] type {ty:?} is not supported (only \"function\" tools)")));
        }
        // Accept the chat-style nested form too.
        let f = tool.get("function").unwrap_or(tool);
        let mut fn_obj = Vec::new();
        for key in ["name", "description", "parameters", "strict"] {
            if let Some(v) = f.get(key).filter(|v| !v.is_null()) {
                fn_obj.push((key, v.clone()));
            }
        }
        out.push(obj(vec![("type", jstr("function")), ("function", obj(fn_obj))]));
    }
    Ok(Some(Json::Array(out)))
}

/// `tool_choice` `{"type":"function","name":..}` -> chat `{"type":"function","function":{"name":..}}`.
fn translate_tool_choice(root: &Json) -> Option<Json> {
    let tc = root.get("tool_choice").filter(|v| !v.is_null())?;
    if tc.get("type").and_then(Json::as_str) == Some("function")
        && tc.get("function").is_none()
        && let Some(name) = tc.get("name")
    {
        return Some(obj(vec![("type", jstr("function")), ("function", obj(vec![("name", name.clone())]))]));
    }
    Some(tc.clone())
}

/// `text.format` -> chat `response_format`.
fn translate_text_format(root: &Json) -> Result<Option<Json>, HttpErr> {
    let Some(fmt) = root.get("text").and_then(|t| t.get("format")).filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match fmt.get("type").and_then(Json::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(obj(vec![("type", jstr("json_object"))]))),
        Some("json_schema") => {
            let schema = fmt
                .get("schema")
                .filter(|v| !v.is_null())
                .ok_or_else(|| bad("\"text.format.schema\" is required for type \"json_schema\""))?;
            let mut js = vec![("schema", schema.clone())];
            for key in ["name", "strict"] {
                if let Some(v) = fmt.get(key) {
                    js.push((key, v.clone()));
                }
            }
            Ok(Some(obj(vec![("type", jstr("json_schema")), ("json_schema", obj(js))])))
        }
        _ => Err(bad("\"text.format.type\" must be \"text\", \"json_object\" or \"json_schema\"")),
    }
}

/// Translate a Responses request body into an equivalent `/v1/chat/completions` body.
pub(crate) fn translate_request(root: &Json) -> Result<Json, HttpErr> {
    let Json::Object(entries) = root else {
        return Err(bad("request body must be a JSON object"));
    };
    if root.get("conversation").is_some_and(|v| !v.is_null()) {
        return Err(bad("\"conversation\" is not supported"));
    }
    if root.get("store").is_some_and(|v| !v.is_null() && v.as_bool().is_none()) {
        return Err(bad("\"store\" must be a boolean"));
    }
    if root.get("background").and_then(Json::as_bool) == Some(true) {
        return Err(bad("\"background\" mode is not supported"));
    }
    let mut out: Vec<(String, Json)> = entries
        .iter()
        .filter(|(k, _)| !CONSUMED_KEYS.contains(&k.as_str()))
        .cloned()
        .collect();
    let mut set = |k: &str, v: Json| out.push((k.to_string(), v));
    set("messages", Json::Array(translate_input(root)?));
    if let Some(m) = root.get("max_output_tokens").filter(|v| !v.is_null()) {
        set("max_tokens", m.clone());
    }
    if let Some(t) = translate_tools(root)? {
        set("tools", t);
    }
    if let Some(tc) = translate_tool_choice(root) {
        set("tool_choice", tc);
    }
    if let Some(rf) = translate_text_format(root)? {
        set("response_format", rf);
    }
    if let Some(r) = root.get("reasoning").filter(|v| !v.is_null()) {
        match r.get("effort").filter(|v| !v.is_null()) {
            None => {}
            Some(Json::String(e)) => {
                let mapped = if e == "minimal" { "low" } else { e.as_str() };
                if mapped == "none" {
                    set("enable_thinking", Json::Bool(false));
                }
                set("reasoning_effort", jstr(mapped));
            }
            Some(_) => return Err(bad("\"reasoning.effort\" must be a string")),
        }
    }
    Ok(Json::Object(out))
}

struct Prepared {
    chat_root: Json,
    opts: ParsedGenOpts,
    enc: EncodedChat,
    grammar: Option<(Grammar, GrammarActivation)>,
    tools: Option<(tools::ToolFamily, Vec<tools::ToolDef>)>,
    ext: super::logprobs::SampleExt,
    images: Vec<crate::vision::media::PendingImage>,
    audio: Vec<crate::vision::media::PendingAudio>,
}

/// Translate + parse + render: the same pipeline `/v1/chat/completions` runs.
fn prepare(
    root: &Json, linked: Option<&store::Resolved>, sched: &SharedScheduler, tok: &Tokenizer,
) -> Result<Prepared, HttpErr> {
    let chat_root = translate_request(linked.map_or(root, |input| &input.root))?;
    let disable_think = thinking_disabled_with_defaults(&chat_root, &sched.chat_render.default_kwargs);
    let opts = parse_gen_opts(&chat_root, sched, SamplingContext::chat(disable_think))?;
    // `logit_bias` applies as on chat; per-token logprobs have no Responses output shape here yet.
    if chat_root.get("top_logprobs").is_some_and(|v| !v.is_null()) || chat_root.get("logprobs").is_some_and(|v| !v.is_null()) {
        return Err(bad("\"top_logprobs\"/\"logprobs\" are not supported on /v1/responses"));
    }
    let (ext, _) = super::logprobs::parse_sample_ext(&chat_root, true, tok.vocab_size())?;
    let mut media = sched.vision().map(|v| super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() });
    let mut audio = sched.audio().filter(|_| linked.is_none()).map(|a| AudioParts { marker: a.marker.clone(), files: Vec::new() });
    let family = tools::ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) = tools::parse_tools_and_choice_sorted(&chat_root, sched.chat_render.sort_tools).map_err(|e| bad(e.to_string()))?;
    let mut chat_root = chat_root;
    let mut enc = if let Some(enc) = linked.and_then(|input| {
        store::encode_delta(input, sched, tok, &chat_root, family, disable_think, &opts.lora)
    }) {
        enc
    } else {
        let raw_messages = super::chat::parse_messages_multimodal(&chat_root, media.as_mut(), audio.as_mut())
            .map_err(|e| bad(e.to_string()))?;
        let img_marker = media.as_ref().filter(|m| !m.files.is_empty()).map(|m| m.marker.as_str());
        let aud_marker = audio.as_ref().filter(|a| !a.files.is_empty()).map(|a| a.marker.as_str());
        if img_marker.is_some() || aud_marker.is_some() {
            chat_root = super::media::flatten_media_with_audio(&chat_root, img_marker, aud_marker);
        }
        sched.chat_render.encode_openai_request(
            tok, &chat_root, &raw_messages, &tool_defs, &tool_choice, family, disable_think,
        ).map_err(|e| bad(e.to_string()))?
    };
    let files = media.map(|m| m.files).unwrap_or_default();
    let clips = audio.map(|a| a.files).unwrap_or_default();
    let (images, audio) = if clips.is_empty() {
        (super::media::apply_images(sched, &files, &mut enc).map_err(|e| bad(e.to_string()))?, Vec::new())
    } else {
        super::media::apply_media(sched, &files, &clips, &mut enc)?
    };
    let mut opts = opts;
    let grammar = match opts.grammar.take() {
        Some(g) => Some((g, GrammarActivation::OnAnswerStart)),
        None => tools::grammar_cache::compile(
            tok,
            &tool_defs,
            &tool_choice,
            family,
            tools::parse_parallel_tool_calls(&chat_root).unwrap_or(family.default_parallel()),
        )
        .map_err(|e| bad(e.to_string()))?,
    };
    let tools = if tool_choice == tools::ToolChoice::None || tool_defs.is_empty() {
        None
    } else {
        Some((family, tool_defs))
    };
    Ok(Prepared { chat_root, opts, enc, grammar, tools, ext, images, audio })
}

/// `POST /v1/responses/input_tokens`: prompt token count after rendering.
pub(super) fn handle_input_tokens(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> Result<(), HttpErr> {
    let root = parse_json_body(req)?;
    let items = input_items(&root);
    if audio_count(items) != 0 || has_audio_output(items) {
        return Err(bad(audio_parts::COUNT_ERROR));
    }
    let linked = store::resolve(&root, &sched.responses)?;
    let p = prepare(&root, Some(&linked), sched, tok)?;
    let body = format!("{{\"object\":\"response.input_tokens\",\"input_tokens\":{}}}", p.enc.tokens.len());
    let _ = write_json(stream, 200, &body);
    Ok(())
}

/// `POST /v1/responses`.
pub(super) fn handle_responses(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> Result<(), HttpErr> {
    let root = parse_json_body(req)?;
    let items = input_items(&root);
    let count = audio_count(items);
    if count != 0 && (root.get("store").and_then(Json::as_bool) != Some(false) || root.get("previous_response_id").is_some()) {
        return Err(bad(AUDIO_STORE_ERROR));
    }
    if has_audio_output(items) {
        return Err(bad(AUDIO_OUTPUT_ERROR));
    }
    audio_parts::check_generation(count, sched.audio().is_some())?;
    // Audio requests are stateless and do not need a cloned canonical transcript.
    let linked = (count == 0).then(|| store::resolve(&root, &sched.responses)).transpose()?;
    let Prepared { chat_root, opts, mut enc, grammar, tools, ext, images, audio } = prepare(&root, linked.as_ref(), sched, tok)?;
    let has_media = !images.is_empty() || !audio.is_empty();
    let n_prompt = enc.tokens.len();
    if !images.is_empty() && n_prompt >= sched.ctx_size {
        return Err((400, "context_length_exceeded", format!("prompt with images ({n_prompt} tokens) exceeds server ctx_size ({})", sched.ctx_size)));
    }
    let spill_state = Arc::new(super::ctx_shift::RequestSpillState::default());
    let escalate_req = match root.get("kv_spill_escalate_exact") {
        None | Some(Json::Null) => false,
        Some(Json::Bool(b)) => *b,
        Some(_) => return Err(bad("\"kv_spill_escalate_exact\" must be a boolean")),
    };
    let escalate_exact = escalate_req && linked.as_ref().is_some_and(|input| input.previous.is_some());
    let persist = root.get("store").and_then(Json::as_bool) != Some(false);
    let exact_prompt_tokens = persist.then(|| enc.tokens.clone());
    enc.tokens = super::ctx_shift::fit_prompt(std::mem::take(&mut enc.tokens), sched.ctx_size, sched.persist()).map_err(|t| {
        (400, "context_length_exceeded", format!("prompt length ({} tokens) exceeds server ctx_size ({})", t.len(), sched.ctx_size))
    })?;
    let prompt_len = enc.tokens.len();
    if prompt_len < n_prompt {
        let blk = crate::kvcache::tq4::paged_sealed::PAGE_TOKENS;
        let dropped = n_prompt - prompt_len;
        spill_state.record(super::ctx_shift::SpillTelemetry {
            reason: "ctx_shift",
            mass: dropped as f32 / n_prompt.max(1) as f32,
            churn: dropped.div_ceil(blk) as u32,
            top_k: prompt_len.div_ceil(blk),
            total_blocks: n_prompt.div_ceil(blk),
        });
        sched.metrics.record_kv_spill_event();
    } else if escalate_exact {
        let blk = crate::kvcache::tq4::paged_sealed::PAGE_TOKENS;
        let prior_tokens = root
            .get("previous_response_id")
            .and_then(Json::as_str)
            .and_then(|id| sched.responses.exact_recall_tokens(id))
            .map_or(0, |t| t.len());
        let total = prompt_len.max(prior_tokens).div_ceil(blk);
        spill_state.record(super::ctx_shift::SpillTelemetry {
            reason: "escalated_exact",
            mass: 0.0,
            churn: prior_tokens.div_ceil(blk) as u32,
            top_k: total,
            total_blocks: total,
        });
        sched.metrics.record_kv_spill_escalated_exact();
    }
    if let Some(cp) = opts.cache_prefix_tokens
        && cp >= prompt_len
    {
        return Err(bad(format!(
            "\"cache_prefix_tokens\" ({cp}) must be strictly less than encoded prompt length ({prompt_len})"
        )));
    }
    // The Responses API always reports reasoning as a separate output item, unless the client
    // explicitly asks for raw output with `reasoning_format: "none"`.
    let split_reasoning = chat_root.get("reasoning_format").and_then(Json::as_str) != Some("none");
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, prompt_len, sched.ctx_size, sched.persist(), has_media);
    let req_id = sched.alloc_req_id();
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let response_id = store::response_id()?;
    let meta = RespMeta::new(&root, &chat_root, response_id.clone(), created, &sched.alias, opts.params.temperature, opts.params.top_p);
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let tool_stream = opts.stream && tools.is_some();
    let declared_tools = tools.as_ref().map_or(&[][..], |(_, tools)| tools.as_slice());
    let history = if persist && opts.cache_prompt && prompt_len == n_prompt {
        let family = super::tools::ToolFamily::detect(tok, sched.is_qwen4);
        let disable_think = thinking_disabled_with_defaults(&chat_root, &sched.chat_render.default_kwargs);
        store::token_history(sched, tok, &root, family, &enc, disable_think, &opts.lora)
    } else {
        None
    };
    let mut cache = GenerationCache::request(req, &chat_root, declared_tools, &mut enc, n_prompt);
    cache.response_anchor = history.as_ref().map(|h| Arc::clone(&h.anchor));
    cache.kv_spill = Some(Arc::clone(&spill_state));
    cache.escalate_exact = escalate_exact;
    let (tx, rx) = mpsc::channel();
    sched
        .try_enqueue(GenerationJob {
            cache,
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            history_calls: enc.history_calls,
            explicit_prefix_len: if escalate_exact { Some(0) } else { opts.cache_prefix_tokens.or(enc.cache_control_prefix_len) },
            cache_prompt: opts.cache_prompt && !escalate_exact,
            stream: opts.stream,
            protocol: enc.protocol,
            split_reasoning,
            max_new,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar,
            tools,
            ext,
            lora: opts.lora,
            media: images,
            audio,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| e.to_http())?;

    let mut asm = Assembler::new(meta, opts.stream);
    let mut admission = AdmissionEvents::wait(&rx, opts.stream);
    let delay_sse = sched.persist().kv_spill.enabled() || sched.persist().context_shift;
    let mut sse_started = !opts.stream;
    let flush = |asm: &mut Assembler, stream: &mut TcpStream| -> bool {
        let ok = asm.flush_events(stream).is_ok();
        if !ok {
            cancelled.store(true, Ordering::Relaxed);
        }
        ok
    };
    if opts.stream && !delay_sse {
        if begin_sse_with_headers(stream, Some(&admission.header()), spill_state.header().as_deref()).is_err() {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        asm.start();
        if !flush(&mut asm, &mut *stream) {
            return Ok(());
        }
        sse_started = true;
    }
    let mut gen_text = String::new();
    while let Ok(ev) = admission.recv_with(|| super::tools::stream_delta::recv(&rx, stream, tool_stream, &cancelled)) {
        if !matches!(ev, JobEvent::Admitted { .. }) && !sse_started {
            if begin_sse_with_headers(stream, Some(&admission.header()), spill_state.header().as_deref()).is_err() {
                cancelled.store(true, Ordering::Relaxed);
                return Ok(());
            }
            asm.start();
            if !flush(&mut asm, &mut *stream) {
                return Ok(());
            }
            sse_started = true;
        }
        match ev {
            JobEvent::Admitted { .. } => {}
            JobEvent::Delta { reasoning, content, tool_calls, .. } => {
                if persist {
                    gen_text.push_str(&reasoning);
                    gen_text.push_str(&content);
                }
                asm.delta(&reasoning, &content, tool_calls);
                if !flush(&mut asm, &mut *stream) {
                    return Ok(());
                }
            }
            JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, tool_calls } => {
                let reasoning_text = asm.reasoning_text();
                let reasoning_tokens = if reasoning_text.is_empty() {
                    0
                } else {
                    tok.encode(&reasoning_text, false).map_or(0, |t| t.len()).min(completion_tokens)
                };
                let usage = Usage {
                    input: prompt_tokens, cached: reused_tokens, output: completion_tokens, reasoning: reasoning_tokens,
                    prefix_break: opts.stream.then_some(admission.info),
                };
                let body = asm.finish(finish_reason, &tool_calls, usage);
                if persist && !cancelled.load(Ordering::Relaxed)
                    && let Some(linked) = linked {
                    let full_tokens = spill_state.take_transcript_tokens().or_else(|| {
                        let mut toks = exact_prompt_tokens?;
                        if !gen_text.is_empty()
                            && let Ok(out_toks) = tok.encode(&gen_text, false)
                        {
                            toks.extend(out_toks);
                        }
                        Some(toks)
                    });
                    sched.responses.insert_with_tokens(
                        response_id,
                        linked.items,
                        asm.transcript_output(),
                        history,
                        full_tokens,
                    );
                }
                if opts.stream {
                    let _ = asm.flush_events(stream);
                } else {
                    let _ = write_json_with_headers(stream, 200, &body, Some(&admission.header()), spill_state.header().as_deref());
                }
                return Ok(());
            }
            JobEvent::Error { code, message } => {
                if !opts.stream {
                    return Err((code, "server_error", message));
                }
                asm.fail(&message);
                let _ = asm.flush_events(stream);
                return Ok(());
            }
        }
    }
    if opts.stream {
        return Ok(());
    }
    Err((500, "server_error", "scheduler channel closed unexpectedly".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    fn tr(s: &str) -> Result<Json, HttpErr> {
        translate_request(&json::parse(s).map_err(|e| bad(format!("{e:?}")))?)
    }

    #[test]
    fn translates_items_into_chat_history() -> Result<(), HttpErr> {
        let out = tr(r#"{"instructions":"Be brief","max_output_tokens":7,"top_k":3,"input":[
            {"role":"user","content":[{"type":"input_text","text":"hi"}]},
            {"type":"reasoning","content":[{"type":"reasoning_text","text":"think"}]},
            {"type":"function_call","call_id":"c1","name":"f","arguments":"{}"},
            {"type":"function_call","call_id":"c2","name":"g","arguments":"{}"},
            {"type":"function_call_output","call_id":"c1","output":"ok"}],
            "tools":[{"type":"function","name":"f","parameters":{"type":"object"}}],
            "tool_choice":{"type":"function","name":"f"},
            "text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object"}}}}"#)?;
        let msgs = out.get("messages").and_then(Json::as_array).ok_or_else(|| bad("no messages"))?;
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].get("role").and_then(Json::as_str), Some("system"));
        assert_eq!(msgs[2].get("reasoning_content").and_then(Json::as_str), Some("think"));
        assert_eq!(msgs[2].get("tool_calls").and_then(Json::as_array).map(<[Json]>::len), Some(2));
        assert_eq!(msgs[3].get("tool_call_id").and_then(Json::as_str), Some("c1"));
        assert_eq!(out.get("max_tokens").and_then(Json::as_u64), Some(7));
        assert_eq!(out.get("top_k").and_then(Json::as_u64), Some(3));
        let tc_name = out.get("tool_choice").and_then(|t| t.get("function")).and_then(|f| f.get("name"));
        assert_eq!(tc_name.and_then(Json::as_str), Some("f"));
        let rf = out.get("response_format").ok_or_else(|| bad("no response_format"))?;
        assert!(rf.get("json_schema").and_then(|j| j.get("schema")).is_some());
        Ok(())
    }

    #[test]
    fn rejects_bad_shapes() {
        let store = store::ResponseStore::default();
        for (input, status) in [(r#"{"input":"hi","previous_response_id":2}"#, 400), (r#"{"input":"hi","previous_response_id":"resp_1"}"#, 404)] {
            let root = json::parse(input).unwrap();
            assert_eq!(store::resolve(&root, &store).err().map(|e| e.0), Some(status));
        }
        for body in [
            r#"{}"#,
            r#"{"input":[]}"#,
            r#"{"input":5}"#,
            r#"{"input":[{"role":"tool","content":"x"}]}"#,
            r#"{"input":[{"type":"function_call","name":"f"}]}"#,
            r#"{"input":[{"type":"item_reference","id":"x"}]}"#,
            r#"{"input":"hi","store":"false"}"#,
            r#"{"input":"hi","tools":[{"type":"web_search"}]}"#,
            r#"{"input":"hi","text":{"format":{"type":"json_schema"}}}"#,
        ] {
            assert_eq!(tr(body).map_err(|e| e.0).err(), Some(400), "{body}");
        }
    }
}
