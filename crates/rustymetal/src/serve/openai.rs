//! OpenAI-compatible endpoints: `POST /v1/chat/completions` and `POST /v1/completions`,
//! streaming (SSE) or not, submitted to the shared scheduler.

use crate::json::Json;
use crate::tokenizer::Tokenizer;
use super::chat::{ChatMessage, ThoughtProtocol, json_quote, thinking_disabled_with_defaults};
use super::loop_guard::{GuardRequest, GuardStatus, Wire};
use super::engine::{GenerationCache, GenerationJob, JobEvent, SharedScheduler};
use super::radix::prefix_diag::AdmissionEvents;
use super::http::{HttpRequest, begin_sse_with_headers, write_json_with_headers, write_sse_data};
use super::params::parse_gen_opts;
use super::sampling::SamplingContext;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{SystemTime, UNIX_EPOCH};
use super::{logprobs, parse_json_body, tools};

/// OpenAI SSE stream termination sentinel payload.
const SSE_DONE: &str = "[DONE]";

fn unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

pub(super) fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let loop_guard = GuardRequest::resolve(sched.loop_guard(), &root, Wire::OpenAi)?;
    let disable_think = thinking_disabled_with_defaults(&root, &sched.chat_render.default_kwargs);
    let disable_think = loop_guard.as_ref().map_or(disable_think, |g| g.thinking_disabled(disable_think));
    let opts = parse_gen_opts(&root, sched, SamplingContext::chat(disable_think))?;
    let loop_depth = super::loop_depth::parse(&root, sched)?;
    let loop_usage = super::loop_depth::usage_field(loop_depth, sched);
    let (ext, lp_out) = logprobs::parse_sample_ext(&root, true, tok.vocab_size())?;
    let mut media = sched.vision().map(|v| super::chat::MediaParts { marker: v.marker.clone(), files: Vec::new() });
    let mut audio = sched.audio().map(|a| super::chat::AudioParts { marker: a.marker.clone(), files: Vec::new() });
    let raw_messages: Vec<ChatMessage> = super::chat::parse_messages_multimodal(&root, media.as_mut(), audio.as_mut())
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let family = tools::ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) = tools::parse_tools_and_choice_sorted(&root, sched.chat_render.sort_tools)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let img_marker = sched.vision().filter(|_| media.as_ref().is_some_and(|m| !m.files.is_empty())).map(|v| v.marker.as_str());
    let aud_marker = sched.audio().filter(|_| audio.as_ref().is_some_and(|a| !a.files.is_empty())).map(|a| a.marker.as_str());
    let root = if img_marker.is_some() || aud_marker.is_some() {
        super::media::flatten_media_with_audio(&root, img_marker, aud_marker)
    } else {
        root
    };
    let reasoning_scope = opts.lora.clone().with_loop_depth(loop_depth);
    let enc = sched
        .chat_render
        .encode_openai_media(
            tok,
            &root,
            &raw_messages,
            &tool_defs,
            &tool_choice,
            family,
            disable_think,
            None,
            &reasoning_scope,
        )
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    let grammar_pair = match opts.grammar {
        Some(g) => Some((g, crate::grammar::GrammarActivation::OnAnswerStart)),
        None => tools::grammar_cache::compile(
            tok,
            &tool_defs,
            &tool_choice,
            family,
            tools::parse_parallel_tool_calls(&root).unwrap_or(family.default_parallel()),
        )
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?,
    };
    let mut enc = enc;


    let img_files = media.map(|m| m.files).unwrap_or_default();
    let aud_files = audio.map(|a| a.files).unwrap_or_default();
    let (images, audio_clips) = super::media::apply_media(sched, &img_files, &aud_files, &mut enc)?;
    let has_images = !images.is_empty();
    let has_media = has_images || !audio_clips.is_empty();
    let n_prompt = enc.tokens.len();
    if has_media && n_prompt >= sched.ctx_size {
        let kind = if !images.is_empty() { "images" } else { "audio" };
        return Err((400, "context_length_exceeded", format!("prompt with {kind} ({n_prompt} tokens) exceeds server ctx_size ({})", sched.ctx_size)));
    }
    let spill_state = Arc::new(super::ctx_shift::RequestSpillState::default());
    enc.tokens = super::ctx_shift::fit_prompt(std::mem::take(&mut enc.tokens), sched.ctx_size, sched.persist()).map_err(|t| {
        (400, "context_length_exceeded", format!("prompt length ({} tokens) exceeds server ctx_size ({})", t.len(), sched.ctx_size))
    })?;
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
    if let Some(cp) = opts.cache_prefix_tokens
        && cp >= enc.tokens.len()
    {
        return Err((
            400,
            "invalid_request_error",
            format!("\"cache_prefix_tokens\" ({cp}) must be strictly less than encoded prompt length ({})", enc.tokens.len()),
        ));
    }
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, enc.tokens.len(), sched.ctx_size, sched.persist(), has_media);
    let explicit_prefix_len = opts.cache_prefix_tokens.or(enc.cache_control_prefix_len);

    let mut cache = GenerationCache::request(req, &root, if tool_choice == tools::ToolChoice::None { &[] } else { &tool_defs }, &mut enc, n_prompt);
    cache.kv_spill = Some(Arc::clone(&spill_state));
    cache.loop_depth = loop_depth;
    let active_tools = if tool_choice == tools::ToolChoice::None || tool_defs.is_empty() {
        None
    } else {
        Some((family, tool_defs))
    };

    let req_id = sched.alloc_req_id();
    let tool_stream = active_tools.is_some();
    let chat_id = format!("chatcmpl-rx-{req_id}");
    let created = unix_secs();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let guard_status = loop_guard.as_ref().map(|g| g.status.clone());
    let (tx, rx) = mpsc::channel();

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
            split_reasoning: opts.split_reasoning,
            max_new,
            loop_guard,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: grammar_pair,
            tools: active_tools,
            ext,
            lora: opts.lora,
            media: images,
            audio: audio_clips,
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| e.to_http())?;

    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&chat_id);

    let mut admission = AdmissionEvents::wait(&rx, opts.stream);
    if opts.stream {
        let delay_sse = has_images || sched.persist().kv_spill.enabled() || sched.persist().context_shift;
        let init_chunk = format!(
            "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}"
        );
        let mut sse_started = false;
        let start_sse = |stream: &mut TcpStream, hdr: &str, spill: Option<&str>, started: &mut bool| -> bool {
            if *started { return true; }
            if begin_sse_with_headers(stream, Some(hdr), spill, GuardStatus::header(guard_status.as_ref())).is_err() || write_sse_data(stream, &init_chunk).is_err() {
                return false;
            }
            *started = true;
            true
        };
        if !delay_sse && !start_sse(stream, &admission.header(), spill_state.header().as_deref(), &mut sse_started) {
            cancelled.store(true, Ordering::Relaxed);
            return Ok(());
        }
        while let Ok(ev) = admission.recv_with(|| super::tools::stream_delta::recv(&rx, stream, tool_stream && (!has_images || sse_started), &cancelled)) {
            if has_images && !sse_started && let JobEvent::Error { code, message } = ev {
                return Err((code, super::media::vision_error_type(code, &message, "server_error"), message));
            }
            if !matches!(ev, JobEvent::Admitted { .. })
                && !start_sse(stream, &admission.header(), spill_state.header().as_deref(), &mut sse_started)
            {
                cancelled.store(true, Ordering::Relaxed);
                return Ok(());
            }
            match ev {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta { reasoning, content, tool_calls, logprobs: lps } => {
                    let mut fields = Vec::new();
                    if !reasoning.is_empty() {
                        fields.push(format!("\"reasoning_content\":{}", json_quote(&reasoning)));
                    }
                    if !content.is_empty() {
                        fields.push(format!("\"content\":{}", json_quote(&content)));
                    }
                    if !tool_calls.is_empty() {
                        let tool_calls = coalesce_tool_deltas(tool_calls);
                        let mut tc_items = Vec::with_capacity(tool_calls.len());
                        for tc in tool_calls {
                            let mut fn_fields = Vec::new();
                            if let Some(name) = tc.name {
                                fn_fields.push(format!("\"name\":{}", json_quote(&name)));
                            }
                            fn_fields.push(format!("\"arguments\":{}", json_quote(&tc.arguments_delta)));
                            let id_part = match tc.id {
                                Some(id) => format!("\"id\":{},\"type\":\"function\",", json_quote(&id)),
                                None => String::new(),
                            };
                            tc_items.push(format!(
                                "{{\"index\":{},{id_part}\"function\":{{{}}}}}",
                                tc.index,
                                fn_fields.join(",")
                            ));
                        }
                        fields.push(format!("\"tool_calls\":[{}]", tc_items.join(",")));
                    }
                    if fields.is_empty() && lps.is_empty() {
                        continue;
                    }
                    let lp_field = if lp_out.chat && !lps.is_empty() {
                        format!(",\"logprobs\":{}", logprobs::chat_logprobs_json(tok, &lps))
                    } else {
                        String::new()
                    };
                    let chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{{}}}{lp_field},\"finish_reason\":null}}]}}",
                        fields.join(",")
                    );
                    if write_sse_data(stream, &chunk).is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let end_chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}",
                        json_quote(finish_reason)
                    );
                    let _ = write_sse_data(stream, &end_chunk);
                    // `stream_options.include_usage`: one more chunk with empty `choices`.
                    if opts.include_usage {
                        let prefix_break = json_quote(&admission.info.to_string());
                        let usage_chunk = format!(
                            "{{\"id\":{id_q},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{model_q},\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}{loop_usage},\"prefix_break\":{prefix_break}}}}}",
                            prompt_tokens + completion_tokens
                        );
                        let _ = write_sse_data(stream, &usage_chunk);
                    }
                    let _ = write_sse_data(stream, SSE_DONE);
                    return Ok(());
                }
                JobEvent::Error { message, .. } => {
                    let err_chunk = format!("{{\"error\":{{\"message\":{}}}}}", json_quote(&message));
                    let _ = write_sse_data(stream, &err_chunk);
                    let _ = write_sse_data(stream, SSE_DONE);
                    return Ok(());
                }
            }
        }
        Ok(())
    } else {
        let mut full_reasoning = String::new();
        let mut full_content = String::new();
        let mut all_lps = Vec::new();
        while let Ok(ev) = admission.recv(&rx) {
            match ev {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta { reasoning, content, logprobs: lps, .. } => {
                    full_reasoning.push_str(&reasoning);
                    full_content.push_str(&content);
                    all_lps.extend(lps);
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, tool_calls } => {
                    let reasoning_field = if !full_reasoning.is_empty() {
                        format!(",\"reasoning_content\":{}", json_quote(&full_reasoning))
                    } else {
                        String::new()
                    };
                    let (content_repr, tc_field) = if tool_calls.is_empty() {
                        (json_quote(&full_content), String::new())
                    } else {
                        let crepr = if full_content.is_empty() {
                            "null".to_string()
                        } else {
                            json_quote(&full_content)
                        };
                        let items: Vec<String> = tool_calls
                            .iter()
                            .map(|tc| {
                                format!(
                                    "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                                    json_quote(&tc.id),
                                    json_quote(&tc.name),
                                    json_quote(&tc.arguments_json)
                                )
                            })
                            .collect();
                        (crepr, format!(",\"tool_calls\":[{}]", items.join(",")))
                    };
                    let lp_field = if lp_out.chat {
                        format!(",\"logprobs\":{}", logprobs::chat_logprobs_json(tok, &all_lps))
                    } else {
                        String::new()
                    };
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"chat.completion\",\"created\":{created},\"model\":{model_q},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_repr}{reasoning_field}{tc_field}}}{lp_field},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}{loop_usage}}}}}",
                        json_quote(finish_reason),
                        prompt_tokens + completion_tokens
                    );
                    let _ = write_json_with_headers(stream, 200, &body, Some(&admission.header()), spill_state.header().as_deref(), GuardStatus::header(guard_status.as_ref()));
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    return Err((code, super::media::vision_error_type(code, &message, "server_error"), message));
                }
            }
        }
        Err((500, "server_error", "scheduler channel closed unexpectedly".into()))
    }
}

pub(super) fn handle_raw_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    sched: &Arc<SharedScheduler>,
    tok: &Tokenizer,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let loop_guard = GuardRequest::resolve(sched.loop_guard(), &root, Wire::OpenAi)?;
    let opts = parse_gen_opts(&root, sched, SamplingContext::raw())?;
    let loop_depth = super::loop_depth::parse(&root, sched)?;
    let loop_usage = super::loop_depth::usage_field(loop_depth, sched);
    let (ext, lp_out) = logprobs::parse_sample_ext(&root, false, tok.vocab_size())?;
    let Some(prompt_str) = root.get("prompt").and_then(Json::as_str) else {
        return Err((400, "invalid_request_error", "missing string \"prompt\" field".into()));
    };
    let add_special = root.get("add_bos").and_then(Json::as_bool).unwrap_or(false);
    let tokens = tok
        .encode(prompt_str, add_special)
        .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
    if tokens.is_empty() {
        return Err((400, "invalid_request_error", "\"prompt\" encoded to 0 tokens".into()));
    }
    let n_prompt = tokens.len();
    let spill_state = Arc::new(super::ctx_shift::RequestSpillState::default());
    let tokens = super::ctx_shift::fit_prompt(tokens, sched.ctx_size, sched.persist()).map_err(|t| {
        (400, "context_length_exceeded", format!("prompt length ({} tokens) exceeds server ctx_size ({})", t.len(), sched.ctx_size))
    })?;
    if tokens.len() < n_prompt {
        let blk = crate::kvcache::tq4::paged_sealed::PAGE_TOKENS;
        let dropped = n_prompt - tokens.len();
        spill_state.record(super::ctx_shift::SpillTelemetry {
            reason: "ctx_shift",
            mass: dropped as f32 / n_prompt.max(1) as f32,
            churn: dropped.div_ceil(blk) as u32,
            top_k: tokens.len().div_ceil(blk),
            total_blocks: n_prompt.div_ceil(blk),
        });
        sched.metrics.record_kv_spill_event();
    }
    if let Some(cp) = opts.cache_prefix_tokens
        && cp >= tokens.len()
    {
        return Err((
            400,
            "invalid_request_error",
            format!("\"cache_prefix_tokens\" ({cp}) must be strictly less than encoded prompt length ({})", tokens.len()),
        ));
    }
    let max_new = super::ctx_shift::max_new_budget(opts.max_tokens, tokens.len(), sched.ctx_size, sched.persist(), false);
    let req_id = sched.alloc_req_id();
    let cmpl_id = format!("cmpl-rx-{req_id}");
    let created = unix_secs();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _disconnect_watch = sched.watch_disconnect(stream, &cancelled);
    let guard_status = loop_guard.as_ref().map(|g| g.status.clone());
    let (tx, rx) = mpsc::channel();
    let mut cache = GenerationCache::lane_only(req, &root);
    cache.kv_spill = Some(Arc::clone(&spill_state));
    cache.loop_depth = loop_depth;

    sched
        .try_enqueue(GenerationJob {
            cache,
            req_id,
            prompt_tokens: tokens,
            system_prefix_len: 0,
            history_calls: 0,
            explicit_prefix_len: opts.cache_prefix_tokens,
            cache_prompt: opts.cache_prompt && loop_depth.is_none(),
            stream: opts.stream,
            protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
            split_reasoning: false,
            max_new,
            loop_guard,
            params: opts.params,
            custom_dry_breakers: opts.custom_dry_breakers,
            seed: opts.seed,
            stop_strings: opts.stop_strings,
            grammar: opts.grammar.map(|g| (g, crate::grammar::GrammarActivation::OnAnswerStart)),
            tools: None,
            ext,
            lora: opts.lora,
            media: Vec::new(),
            audio: Vec::new(),
            cancelled: Arc::clone(&cancelled),
            tx,
        })
        .map_err(|e| e.to_http())?;

    let model_q = json_quote(&sched.alias);
    let id_q = json_quote(&cmpl_id);
    let mut admission = AdmissionEvents::wait(&rx, opts.stream);

    if opts.stream {
        let delay_sse = sched.persist().kv_spill.enabled() || sched.persist().context_shift;
        let mut sse_started = false;
        if !delay_sse {
            if begin_sse_with_headers(stream, Some(&admission.header()), spill_state.header().as_deref(), GuardStatus::header(guard_status.as_ref())).is_err() {
                cancelled.store(true, Ordering::Relaxed);
                return Ok(());
            }
            sse_started = true;
        }
        let mut text_offset = 0usize;
        while let Ok(ev) = admission.recv(&rx) {
            if !matches!(ev, JobEvent::Admitted { .. }) && !sse_started {
                if begin_sse_with_headers(stream, Some(&admission.header()), spill_state.header().as_deref(), GuardStatus::header(guard_status.as_ref())).is_err() {
                    cancelled.store(true, Ordering::Relaxed);
                    return Ok(());
                }
                sse_started = true;
            }
            match ev {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta { content, logprobs: lps, .. } if !content.is_empty() || !lps.is_empty() => {
                    let cq = json_quote(&content);
                    let (lp_field, probs_field) = raw_logprob_fields(tok, lp_out, &lps, &mut text_offset);
                    let chunk = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":{cq}{probs_field},\"choices\":[{{\"index\":0,\"text\":{cq}{lp_field},\"finish_reason\":null}}]}}"
                    );
                    if write_sse_data(stream, &chunk).is_err() {
                        cancelled.store(true, Ordering::Relaxed);
                        return Ok(());
                    }
                }
                JobEvent::Delta { .. } => {}
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let usage_field = if opts.include_usage {
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}{loop_usage}}}",
                            prompt_tokens + completion_tokens
                        )
                    } else {
                        String::new()
                    };
                    let end = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":\"\",\"stop\":true,\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]{usage_field}}}",
                        json_quote(finish_reason)
                    );
                    let _ = write_sse_data(stream, &end);
                    let _ = write_sse_data(stream, SSE_DONE);
                    return Ok(());
                }
                JobEvent::Error { message, .. } => {
                    let err_chunk = format!("{{\"error\":{{\"message\":{}}}}}", json_quote(&message));
                    let _ = write_sse_data(stream, &err_chunk);
                    let _ = write_sse_data(stream, SSE_DONE);
                    return Ok(());
                }
            }
        }
        Ok(())
    } else {
        let mut text_out = String::new();
        let mut all_lps = Vec::new();
        while let Ok(ev) = admission.recv(&rx) {
            match ev {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta { content, logprobs: lps, .. } => {
                    text_out.push_str(&content);
                    all_lps.extend(lps);
                }
                JobEvent::Done { finish_reason, prompt_tokens, reused_tokens, completion_tokens, .. } => {
                    let tq = json_quote(&text_out);
                    let (lp_field, probs_field) = raw_logprob_fields(tok, lp_out, &all_lps, &mut 0);
                    let body = format!(
                        "{{\"id\":{id_q},\"object\":\"text_completion\",\"created\":{created},\"model\":{model_q},\"content\":{tq}{probs_field},\"choices\":[{{\"index\":0,\"text\":{tq}{lp_field},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{reused_tokens}}}{loop_usage}}}}}",
                        json_quote(finish_reason),
                        prompt_tokens + completion_tokens
                    );
                    let _ = write_json_with_headers(stream, 200, &body, Some(&admission.header()), spill_state.header().as_deref(), GuardStatus::header(guard_status.as_ref()));
                    return Ok(());
                }
                JobEvent::Error { code, message } => {
                    return Err((code, "server_error", message));
                }
            }
        }
        Err((500, "server_error", "scheduler channel closed unexpectedly".into()))
    }
}

/// `(choices[].logprobs, completion_probabilities)` JSON field suffixes for a completions response.
fn raw_logprob_fields(
    tok: &Tokenizer,
    out: logprobs::LogprobOutput,
    lps: &[logprobs::TokenLogprob],
    text_offset: &mut usize,
) -> (String, String) {
    let lp = if out.legacy {
        format!(",\"logprobs\":{}", logprobs::legacy_logprobs_json(tok, lps, text_offset))
    } else {
        String::new()
    };
    let probs = if out.llama {
        format!(",\"completion_probabilities\":{}", logprobs::llama_probs_json(tok, lps))
    } else {
        String::new()
    };
    (lp, probs)
}


/// The parser sends start and arguments separately for Anthropic and Responses. Chat Completions
/// puts at most one delta for each index in a chunk.
fn coalesce_tool_deltas(
    deltas: Vec<super::tools::ToolCallDelta>,
) -> Vec<super::tools::ToolCallDelta> {
    let mut merged: Vec<super::tools::ToolCallDelta> = Vec::with_capacity(deltas.len());
    for delta in deltas {
        if let Some(previous) = merged.last_mut().filter(|last| last.index == delta.index) {
            previous.arguments_delta.push_str(&delta.arguments_delta);
        } else {
            merged.push(delta);
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tools::{ToolChoice, ToolFamily, ToolStreamParser};

    #[test]
    fn openai_coalesces_two_tool_starts_and_arguments_by_index() -> Result<(), (u16, &'static str, String)> {
        let tools = crate::json::parse(r#"{"tools":[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"g"}}]}"#)
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
        let (tools, choice) = crate::serve::tools::parse_tools_and_choice_sorted(&tools, false)
            .map_err(|e| (400, "invalid_request_error", e.to_string()))?;
        assert_eq!(choice, ToolChoice::Auto);
        let mut parser = ToolStreamParser::new(true, ToolFamily::QwenJson, tools, 7);
        let pieces = ["<tool_", "call>", r#"{"name":"f","arguments":{"a":1}}"#, "</tool_call>",
            "<tool", "_call>", r#"{"name":"g","arguments":{"b":2}}"#, "</tool_call>"];
        let mut deltas = Vec::new();
        for text in pieces {
            let (content, events) = parser.push(text);
            assert!(content.is_empty());
            deltas.extend(events);
        }
        // Anthropic and Responses read the unmodified two-phase deltas.
        assert_eq!(deltas.len(), 4);
        assert!(deltas[0].name.is_some() && deltas[0].arguments_delta.is_empty());
        assert!(deltas[1].name.is_none() && deltas[1].id.is_none());
        let merged = coalesce_tool_deltas(deltas);
        assert_eq!(merged.len(), 2);
        for (index, name) in ["f", "g"].into_iter().enumerate() {
            assert_eq!(merged[index].index, index);
            assert_eq!(merged[index].name.as_deref(), Some(name));
            assert!(merged[index].id.is_some());
            assert!(!merged[index].arguments_delta.is_empty());
        }
        Ok(())
    }

    #[test]
    fn length_drops_unclosed_call_even_with_complete_json() {
        let mut parser = ToolStreamParser::new(true, ToolFamily::Generic, Vec::new(), 7);
        let (content, deltas) = parser.push(r#"<tool_call>{"name":"f","arguments":{}}"#);
        assert!(content.is_empty() && deltas.is_empty());
        assert!(parser.finish_on_length().is_empty());
        assert!(parser.completed_calls().is_empty());
    }

    #[test]
    fn sse_done_sentinel_emits_exact_frame() -> std::io::Result<()> {
        use std::io::Read;
        use std::net::{Shutdown, TcpListener};

        assert_eq!(SSE_DONE, "[DONE]");
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let mut client = TcpStream::connect(addr)?;
        let (mut server, _) = listener.accept()?;
        write_sse_data(&mut server, SSE_DONE)?;
        server.shutdown(Shutdown::Write)?;
        let mut buf = String::new();
        client.read_to_string(&mut buf)?;
        assert_eq!(buf, "data: [DONE]\n\n");
        Ok(())
    }
}
