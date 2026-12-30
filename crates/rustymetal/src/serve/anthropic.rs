//! Anthropic Messages API (`POST /v1/messages` and `POST /v1/messages/count_tokens`) for
//! drop-in compatibility with Anthropic SDKs, Claude Code, and IDE agents.

use super::chat::{json_quote, thinking_disabled_with_defaults};
#[cfg(test)]
use super::chat::ChatMessage;
use super::loop_guard::{GuardRequest, GuardStatus, Wire};
use super::engine::{GenerationCache, GenerationJob, JobEvent, SharedScheduler};
use super::radix::prefix_diag::AdmissionEvents;
use super::http::{HttpRequest, begin_sse_with_headers, write_json, write_json_with_headers};
use super::audio_parts;
use super::params::parse_gen_opts;
use super::sampling::SamplingContext;
use super::parse_json_body;
use super::tools::{
    ToolChoice, ToolDef, ToolFamily, parse_parallel_tool_calls,
};
use crate::grammar::cached_compile_json_schema;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use std::io::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

fn cache_creation_tokens(cache_prompt: bool, prompt: usize, reused: usize) -> usize {
    if cache_prompt { prompt.saturating_sub(reused) } else { 0 }
}

fn write_anthropic_sse(stream: &mut TcpStream, event: &str, data: &str) -> std::io::Result<()> {
    let payload = format!("event: {event}\ndata: {data}\n\n");
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

pub fn write_anthropic_error(stream: &mut TcpStream, code: u16, err_type: &str, msg: &str) {
    let body = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":{},\"message\":{}}}}}",
        json_quote(err_type),
        json_quote(msg)
    );
    let _ = write_json(stream, code, &body);
}

fn parse_anthropic_tools(
    root: &Json,
    sort_tools: bool,
) -> std::result::Result<(Vec<ToolDef>, ToolChoice), (u16, &'static str, String)> {
    let bad = |m: String| (400u16, "invalid_request_error", m);
    let mut tools = Vec::new();
    if let Some(t_val) = root.get("tools").filter(|v| !v.is_null()) {
        let arr = t_val
            .as_array()
            .ok_or_else(|| bad("\"tools\" must be an array".into()))?;
        for (i, item) in arr.iter().enumerate() {
            let Some(name) = item.get("name").and_then(Json::as_str) else {
                return Err(bad(format!("tools[{i}] missing string \"name\"")));
            };
            if name.is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(bad(format!(
                    "tools[{i}] invalid tool name {name:?} (must match [A-Za-z0-9_-]+)"
                )));
            }
            let description = item
                .get("description")
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_string();
            let parameters = item
                .get("input_schema")
                .or_else(|| item.get("parameters"))
                .cloned()
                .unwrap_or_else(|| Json::Object(vec![("type".into(), Json::String("object".into()))]))
                .canonicalized(Some(sort_tools));
            let strict = item.get("strict").and_then(Json::as_bool).unwrap_or(false);
            if strict {
                cached_compile_json_schema(&parameters).map_err(|e| bad(e.to_string()))?;
            }
            tools.push(ToolDef {
                name: name.to_string(),
                description,
                parameters,
                strict,
            });
        }
    }

    if sort_tools {
        tools.sort_by(|a, b| a.name.cmp(&b.name));
    }
    let choice = match root.get("tool_choice").filter(|v| !v.is_null()) {
        None => ToolChoice::Auto,
        Some(Json::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "any" | "required" => ToolChoice::Required,
            other => return Err(bad(format!("unsupported tool_choice {other:?}"))),
        },
        Some(obj @ Json::Object(_)) => {
            let Some(ty) = obj.get("type").and_then(Json::as_str) else {
                return Err(bad("tool_choice object missing string \"type\"".into()));
            };
            match ty {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "any" | "required" => ToolChoice::Required,
                "tool" | "function" => {
                    let name = obj
                        .get("name")
                        .and_then(Json::as_str)
                        .ok_or_else(|| bad("tool_choice.type=\"tool\" missing \"name\"".into()))?;
                    ToolChoice::Named(name.to_string())
                }
                other => return Err(bad(format!("unsupported tool_choice.type {other:?}"))),
            }
        }
        Some(_) => return Err(bad("\"tool_choice\" must be an object or string".into())),
    };
    if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) && tools.is_empty() {
        return Err(bad(
            "\"tool_choice\" requires at least one entry in \"tools\"".into(),
        ));
    }
    if let ToolChoice::Named(ref want) = choice
        && !tools.iter().any(|t| &t.name == want)
    {
        return Err(bad(format!(
            "tool_choice tool {want:?} is not declared in \"tools\""
        )));
    }
    Ok((tools, choice))
}

/// Anthropic `stop_reason` for an engine `finish_reason`: a turn cut by the token budget is
/// `max_tokens` even when it carried calls; `tool_calls` (a turn that ended on its own with calls)
/// is `tool_use`.
fn map_stop_reason(finish_reason: &str) -> &'static str {
    match finish_reason {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        "stop_sequence" => "stop_sequence",
        _ => "end_turn",
    }
}

fn anthropic_thinking_disabled(root: &Json, default_kwargs: &[(String, Json)]) -> bool {
    match root.get("thinking").and_then(|t| t.get("type")).and_then(Json::as_str) {
        Some("disabled") => true,
        Some("enabled") => false,
        _ => thinking_disabled_with_defaults(root, default_kwargs),
    }
}

fn messages(root: &Json) -> &[Json] {
    root.get("messages").and_then(Json::as_array).unwrap_or(&[])
}

fn audio_leaves(root: &Json) -> impl Iterator<Item = &Json> {
    messages(root).iter().flat_map(|m| super::media::tags::message_leaves(m, true))
        .filter(|p| audio_parts::is_audio_part(p))
}

fn has_singleton_tool_audio(root: &Json) -> bool {
    messages(root).iter().flat_map(audio_parts::content_parts).any(|block| {
        block.get("type").and_then(Json::as_str) == Some("tool_result")
            && block.get("content").is_some_and(audio_parts::is_audio_part)
    })
}

/// Handle `POST /v1/messages/count_tokens`.
pub fn handle_count_tokens(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    if audio_leaves(&root).next().is_some() || has_singleton_tool_audio(&root)
        || root.get("system").and_then(Json::as_array).is_some_and(audio_parts::contains_audio)
    {
        return Err((400, "invalid_request_error", audio_parts::COUNT_ERROR.into()));
    }
    let family = ToolFamily::detect(tok, sched.is_qwen4);
    let (tools, choice) = parse_anthropic_tools(&root, sched.chat_render.sort_tools)?;
    let mut media = sched.vision().map(|v| super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() });
    let (msgs, extras, _, history_calls) = parse_anthropic_messages(&root, family, media.as_mut(), None)?;
    let disable_think = anthropic_thinking_disabled(&root, &sched.chat_render.default_kwargs);
    let root = match sched.vision() {
        Some(v) if media.as_ref().is_some_and(|m| !m.files.is_empty()) => super::media::flatten_media(&root, &v.marker),
        _ => root,
    };
    let reasoning_scope = sched
        .lora
        .request_key(&root)
        .unwrap_or_default()
        .with_loop_depth(super::loop_depth::parse(&root, sched).ok().flatten());
    let mut enc = sched
        .chat_render
        .encode_anthropic_media(
            tok,
            &root,
            &msgs,
            &Json::Array(extras),
            &tools,
            &choice,
            family,
            disable_think,
            history_calls,
            None,
            &reasoning_scope,
        )
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let files = media.map(|m| m.files).unwrap_or_default();
    super::media::apply_images(sched, &files, &mut enc).map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let body = format!("{{\"input_tokens\":{}}}", enc.tokens.len());
    let _ = write_json(stream, 200, &body);
    Ok(())
}

/// Handle `POST /v1/messages` (`stream: false` JSON and `stream: true` Anthropic multi-event SSE).
pub fn handle_messages(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let loop_guard = GuardRequest::resolve(sched.loop_guard(), &root, Wire::Anthropic)?;
    let audio_count = audio_leaves(&root).count();
    if audio_count != 0 {
        audio_parts::check_generation(1, sched.audio().is_some())?;
        if audio_parts::spill_requested(&root)? {
            return Err(audio_parts::invalid(audio_parts::SPILL_ERROR));
        }
        audio_parts::check_generation(audio_count, true)?;
    }
    if has_singleton_tool_audio(&root) {
        return Err(audio_parts::invalid("audio input in tool_result is not supported"));
    }
    let wavs = audio_leaves(&root).map(audio_parts::WavPayload::plan).collect::<std::result::Result<Vec<_>, _>>()?;
    let wav_len = audio_parts::combined_wav_size(wavs.iter().map(|wav| wav.len))?;
    let disable_think = anthropic_thinking_disabled(&root, &sched.chat_render.default_kwargs);
    let disable_think = loop_guard.as_ref().map_or(disable_think, |g| g.thinking_disabled(disable_think));
    let loop_depth = super::loop_depth::parse(&root, sched)?;
    let mut opts = parse_gen_opts(&root, sched, SamplingContext::chat(disable_think))?;
    // Anthropic `stop_sequences` alias
    if let Some(ss_val) = root.get("stop_sequences").filter(|v| !v.is_null()) {
        let ss = ss_val.as_array().ok_or_else(|| {
            (
                400u16,
                "invalid_request_error",
                "\"stop_sequences\" must be an array of strings".into(),
            )
        })?;
        for item in ss {
            let s = item.as_str().ok_or_else(|| {
                (
                    400u16,
                    "invalid_request_error",
                    "\"stop_sequences\" items must be strings".into(),
                )
            })?;
            opts.stop_strings.push(s.to_string());
        }
    }

    let family = ToolFamily::detect(tok, sched.is_qwen4);
    let (tools, choice) = parse_anthropic_tools(&root, sched.chat_render.sort_tools)?;
    let reasoning_scope = opts.lora.clone().with_loop_depth(loop_depth);
    let mut media = sched.vision().map(|v| super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() });
    let (mut enc, active, clips) = if let Some(a) = sched.audio().filter(|_| !wavs.is_empty()) {
        let active = audio_parts::ActiveWav::acquire(wav_len)?;
        let img_marker = sched.vision().map(|v| v.marker.as_str());
        let tags = super::media::tags::MediaTags::new(
            &root, true, img_marker, &a.marker, sched.chat_render.has_active_jinja(),
        )?;
        let (msgs, extras, _, history_calls) = parse::parse_messages(&root, family, media.as_mut(), None, Some(&tags))?;
        let flat = super::media::flatten_tagged_media(&root, img_marker, &a.marker, true, &tags);
        let enc = sched.chat_render.encode_anthropic_media(
            tok, &flat, &msgs, &Json::Array(extras), &tools, &choice, family, disable_think, history_calls, Some(&tags), &reasoning_scope,
        ).map_err(super::media::tags::render_error)?;
        let clips = wavs.iter().map(audio_parts::WavPayload::decode).collect::<std::result::Result<Vec<_>, _>>()?;
        (enc, Some(active), clips)
    } else {
        let (msgs, extras, _, history_calls) = parse_anthropic_messages(&root, family, media.as_mut(), None)?;
        let flat = media.as_ref().filter(|m| !m.files.is_empty())
            .map(|m| super::media::flatten_media(&root, &m.marker));
        let enc = sched.chat_render.encode_anthropic_media(
            tok, flat.as_ref().unwrap_or(&root), &msgs, &Json::Array(extras), &tools, &choice, family, disable_think, history_calls, None, &reasoning_scope,
        ).map_err(|e| audio_parts::invalid(e.to_string()))?;
        (enc, None, Vec::new())
    };
    let files = media.map(|m| m.files).unwrap_or_default();
    let (images, audio) = if clips.is_empty() {
        (super::media::apply_images(sched, &files, &mut enc).map_err(|e| audio_parts::invalid(e.to_string()))?, Vec::new())
    } else {
        super::media::apply_media(sched, &files, &clips, &mut enc)?
    };
    drop(clips);
    drop(active);
    let has_images = !images.is_empty();
    let has_media = has_images || !audio.is_empty();
    let n_prompt = enc.tokens.len();
    if !images.is_empty() && n_prompt >= sched.ctx_size {
        return Err((400, "invalid_request_error", format!("prompt with images ({n_prompt} tokens) exceeds server ctx_size ({})", sched.ctx_size)));
    }
    enc.tokens = super::ctx_shift::fit_prompt(std::mem::take(&mut enc.tokens), sched.ctx_size, sched.persist()).map_err(|t| {
        (400, "invalid_request_error", format!("prompt length ({} tokens) exceeds server ctx_size ({})", t.len(), sched.ctx_size))
    })?;
    let grammar_pair = match opts.grammar {
        Some(g) => Some((g, crate::grammar::GrammarActivation::OnAnswerStart)),
        None => super::tools::grammar_cache::compile(
            tok,
            &tools,
            &choice,
            family,
            parse_parallel_tool_calls(&root).unwrap_or(family.default_parallel()),
        )
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?,
    };

    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, enc.tokens.len(), sched.ctx_size, sched.persist(), has_media);
    let explicit_prefix_len = opts.cache_prefix_tokens.or(enc.cache_control_prefix_len);
    let req_id = sched.alloc_req_id();
    let tool_stream = choice != ToolChoice::None && !tools.is_empty();
    let msg_id = format!("msg_rx_{req_id}");
    let model_name = root
        .get("model")
        .and_then(Json::as_str)
        .unwrap_or(&sched.alias)
        .to_string();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let spill_state = Arc::new(super::ctx_shift::RequestSpillState::default());
    let mut cache = GenerationCache::request(req, &root, if choice == ToolChoice::None { &[] } else { &tools }, &mut enc, n_prompt);
    cache.kv_spill = Some(Arc::clone(&spill_state));
    cache.loop_depth = loop_depth;
    if enc.tokens.len() < n_prompt {
        let blk = crate::kvcache::tq4::paged_sealed::PAGE_TOKENS;
        let dropped = n_prompt - enc.tokens.len();
        spill_state.record(super::ctx_shift::SpillTelemetry {
            reason: "ctx_shift",
            mass: dropped as f32 / n_prompt.max(1) as f32,
            churn: dropped.div_ceil(blk) as u32,
            top_k: enc.tokens.len().div_ceil(blk),
            total_blocks: n_prompt.div_ceil(blk),
        });
        sched.metrics.record_kv_spill_event();
    }
    let guard_status = loop_guard.as_ref().map(|g| g.status.clone());
    let (tx, rx) = mpsc::channel();
    let prompt_len = enc.tokens.len();

    sched
        .try_enqueue(GenerationJob {
            cache,
            req_id,
            prompt_tokens: enc.tokens,
            system_prefix_len: enc.system_prefix_len,
            history_calls: enc.history_calls,
            explicit_prefix_len,
            cache_prompt: opts.cache_prompt && loop_depth.is_none(),
            stream: opts.stream,
            protocol: enc.protocol,
            split_reasoning: true,
            max_new,
            loop_guard,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: grammar_pair,
            tools: if choice == ToolChoice::None {
                None
            } else if !tools.is_empty() {
                Some((family, tools))
            } else {
                None
            },
            ext: Default::default(),
            lora: opts.lora,
            media: images,
            audio,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| match e {
            super::engine::EnqueueError::QueueFull { limit } => (
                429,
                "rate_limit_error",
                format!("model request queue is full (limit={limit})"),
            ),
            super::engine::EnqueueError::Shutdown => (529, "overloaded_error", "server is shutting down".into()),
            super::engine::EnqueueError::Internal(m) => (500, "api_error", m),
        })?;

    let id_q = json_quote(&msg_id);
    let model_q = json_quote(&model_name);

    let mut admission = AdmissionEvents::wait(&rx, opts.stream);
    if opts.stream {
        let delay_sse = has_images || sched.persist().kv_spill.enabled() || sched.persist().context_shift;
        let cached_at_admission = admission.reused_tokens;
        let cache_creation = cache_creation_tokens(admission.cache_enabled, prompt_len, cached_at_admission);
        let msg_start = format!(
            "{{\"type\":\"message_start\",\"message\":{{\"id\":{id_q},\"type\":\"message\",\"role\":\"assistant\",\"model\":{model_q},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt_len},\"cache_read_input_tokens\":{cached_at_admission},\"cache_creation_input_tokens\":{cache_creation},\"output_tokens\":0}}}}}}"
        );
        let mut sse_started = false;
        let start_sse = |stream: &mut TcpStream, hdr: &str, spill: Option<&str>, started: &mut bool| -> bool {
            if *started { return true; }
            if begin_sse_with_headers(stream, Some(hdr), spill, GuardStatus::header(guard_status.as_ref())).is_err()
                || write_anthropic_sse(stream, "message_start", &msg_start).is_err()
            {
                return false;
            }
            *started = true;
            true
        };
        if !delay_sse && !start_sse(stream, &admission.header(), spill_state.header().as_deref(), &mut sse_started) {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }

        // Track open Anthropic content block: None | Some((index, "thinking"|"text"|"tool_use"))
        let mut cur_block: Option<(usize, &'static str)> = None;
        let mut next_block_idx = 0usize;
        let mut tool_block_indices: Vec<usize> = Vec::new();

        let close_cur = |s: &mut TcpStream, cur: &mut Option<(usize, &'static str)>| -> bool {
            if let Some((bi, kind)) = cur.take() {
                if kind == "thinking" {
                    let sig = format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"rustymetal-t2\"}}}}"
                    );
                    if write_anthropic_sse(s, "content_block_delta", &sig).is_err() {
                        return false;
                    }
                }
                let stop = format!("{{\"type\":\"content_block_stop\",\"index\":{bi}}}");
                if write_anthropic_sse(s, "content_block_stop", &stop).is_err() {
                    return false;
                }
            }
            true
        };

        while let Ok(ev) = admission.recv_with(|| super::tools::stream_delta::recv(&rx, stream, tool_stream && (!has_images || sse_started), &cancelled)) {
            if has_images && !sse_started && let JobEvent::Error { code, message } = ev {
                return Err((code, super::media::vision_error_type(code, &message, "api_error"), message));
            }
            if !matches!(ev, JobEvent::Admitted { .. })
                && !start_sse(stream, &admission.header(), spill_state.header().as_deref(), &mut sse_started)
            {
                cancelled.store(true, Ordering::Relaxed);
                return Ok(());
            }
            match ev {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta {
                    reasoning,
                    content,
                    tool_calls,
                    ..
                } => {
                    if !reasoning.is_empty() {
                        if cur_block.map(|(_, k)| k) != Some("thinking") {
                            if !close_cur(stream, &mut cur_block) {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            let bi = next_block_idx;
                            next_block_idx += 1;
                            let st = format!(
                                "{{\"type\":\"content_block_start\",\"index\":{bi},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                            );
                            if write_anthropic_sse(stream, "content_block_start", &st).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            cur_block = Some((bi, "thinking"));
                        }
                        let bi = cur_block.map(|(i, _)| i).unwrap_or(0);
                        let dl = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                            json_quote(&reasoning)
                        );
                        if write_anthropic_sse(stream, "content_block_delta", &dl).is_err() {
                            cancelled.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                    if !content.is_empty() {
                        if cur_block.map(|(_, k)| k) != Some("text") {
                            if !close_cur(stream, &mut cur_block) {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            let bi = next_block_idx;
                            next_block_idx += 1;
                            let st = format!(
                                "{{\"type\":\"content_block_start\",\"index\":{bi},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                            );
                            if write_anthropic_sse(stream, "content_block_start", &st).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            cur_block = Some((bi, "text"));
                        }
                        let bi = cur_block.map(|(i, _)| i).unwrap_or(0);
                        let dl = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                            json_quote(&content)
                        );
                        if write_anthropic_sse(stream, "content_block_delta", &dl).is_err() {
                            cancelled.store(true, Ordering::Relaxed);
                            return Ok(());
                        }
                    }
                    for tc in tool_calls {
                        if let (Some(id), Some(name)) = (tc.id, tc.name) {
                            if !close_cur(stream, &mut cur_block) {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            let bi = next_block_idx;
                            next_block_idx += 1;
                            if tool_block_indices.len() <= tc.index {
                                tool_block_indices.resize(tc.index + 1, bi);
                            }
                            tool_block_indices[tc.index] = bi;
                            let st = format!(
                                "{{\"type\":\"content_block_start\",\"index\":{bi},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}}}",
                                json_quote(&id),
                                json_quote(&name)
                            );
                            if write_anthropic_sse(stream, "content_block_start", &st).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                            cur_block = Some((bi, "tool_use"));
                        }
                        if !tc.arguments_delta.is_empty() {
                            let bi = tool_block_indices
                                .get(tc.index)
                                .copied()
                                .or_else(|| cur_block.map(|(i, _)| i))
                                .unwrap_or(0);
                            let dl = format!(
                                "{{\"type\":\"content_block_delta\",\"index\":{bi},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
                                json_quote(&tc.arguments_delta)
                            );
                            if write_anthropic_sse(stream, "content_block_delta", &dl).is_err() {
                                cancelled.store(true, Ordering::Relaxed);
                                return Ok(());
                            }
                        }
                    }
                }
                JobEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    reused_tokens,
                    completion_tokens,
                    ..
                } => {
                    let _ = close_cur(stream, &mut cur_block);
                    let sr = map_stop_reason(finish_reason);
                    let cache_creation = cache_creation_tokens(admission.cache_enabled, prompt_tokens, reused_tokens);
                    let prefix_break = json_quote(&admission.info.to_string());
                    let md = format!(
                        "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":null}},\"usage\":{{\"input_tokens\":{prompt_tokens},\"cache_read_input_tokens\":{reused_tokens},\"cache_creation_input_tokens\":{cache_creation},\"output_tokens\":{completion_tokens},\"prefix_break\":{prefix_break}}}}}",
                        json_quote(sr)
                    );
                    let _ = write_anthropic_sse(stream, "message_delta", &md);
                    let _ = write_anthropic_sse(
                        stream,
                        "message_stop",
                        "{\"type\":\"message_stop\"}",
                    );
                    return Ok(());
                }
                JobEvent::Error { message, .. } => {
                    let err_ev = format!(
                        "{{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":{}}}}}",
                        json_quote(&message)
                    );
                    let _ = write_anthropic_sse(stream, "error", &err_ev);
                    return Ok(());
                }
            }
        }
        Ok(())
    } else {
        let mut full_reasoning = String::new();
        let mut full_content = String::new();
        while let Ok(ev) = admission.recv(&rx) {
            match ev {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta {
                    reasoning, content, ..
                } => {
                    full_reasoning.push_str(&reasoning);
                    full_content.push_str(&content);
                }
                JobEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    reused_tokens,
                    completion_tokens,
                    tool_calls,
                } => {
                    let mut blocks = Vec::new();
                    if !full_reasoning.is_empty() {
                        blocks.push(format!(
                            "{{\"type\":\"thinking\",\"thinking\":{},\"signature\":\"rustymetal-t2\"}}",
                            json_quote(&full_reasoning)
                        ));
                    }
                    if !full_content.is_empty() || (blocks.is_empty() && tool_calls.is_empty()) {
                        blocks.push(format!(
                            "{{\"type\":\"text\",\"text\":{}}}",
                            json_quote(&full_content)
                        ));
                    }
                    for tc in &tool_calls {
                        let input_raw = if crate::json::parse(&tc.arguments_json).is_ok() {
                            tc.arguments_json.clone()
                        } else {
                            "{}".into()
                        };
                        blocks.push(format!(
                            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{input_raw}}}",
                            json_quote(&tc.id),
                            json_quote(&tc.name)
                        ));
                    }
                    let sr = map_stop_reason(finish_reason);
                    let cache_creation = cache_creation_tokens(admission.cache_enabled, prompt_tokens, reused_tokens);
                    let body = format!(
                        "{{\"id\":{id_q},\"type\":\"message\",\"role\":\"assistant\",\"model\":{model_q},\"content\":[{}],\"stop_reason\":{},\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt_tokens},\"cache_read_input_tokens\":{reused_tokens},\"cache_creation_input_tokens\":{cache_creation},\"output_tokens\":{completion_tokens}}}}}",
                        blocks.join(","),
                        json_quote(sr)
                    );
                    let _ = write_json_with_headers(stream, 200, &body, Some(&admission.header()), spill_state.header().as_deref(), GuardStatus::header(guard_status.as_ref()));
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    return Err((code, super::media::vision_error_type(code, &message, "api_error"), message));
                }
            }
        }
        Err((500, "api_error", "scheduler channel closed unexpectedly".into()))
    }
}

mod parse;
use parse::parse_anthropic_messages;

#[cfg(test)]
mod tests;
