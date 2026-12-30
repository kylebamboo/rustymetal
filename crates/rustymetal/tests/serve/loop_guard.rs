use super::scripted::{Vocab, rule, scripted_model};
use rustymetal::Device;
use rustymetal::json::{self, Json};
use rustymetal::serve::chat::{ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use rustymetal::serve::loop_guard::{
    EffortLevel, GuardPhase, LoopGuardConfig, LoopGuardState, resolve_protocol_tokens, thought_ceiling,
};
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Barrier, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const CALL: &str = r#"{"name":"poll","arguments":{"id":42,"other":0}}"#;
const TEMPLATE: &str = "{# tools #}{{ messages[-1].content }}";

struct Server {
    handle: ShutdownHandle,
    worker: Option<JoinHandle<()>>,
}

impl Server {
    fn start(cfg: ServeConfig, device: Device) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let vocab = Vocab::new(
                &["<think>", "</think>", "<|im_end|>", "<tool_call>", "</tool_call>"],
                &[CALL], Some(TEMPLATE),
            );
            let id = |s| vocab.id(s);
            let rules = [
                // The finite response stays in Monitoring, with a stochastic tie in its answer.
                rule(id("!"), id("A"), &[], &[]),
                rule(id("!"), id("B"), &[], &[]),
                rule(id("A"), id("<|im_end|>"), &[], &[]),
                rule(id("B"), id("<|im_end|>"), &[], &[]),
                // This thought repeats indefinitely. Its close is followed by a tempting reopen.
                rule(id("?"), id("<think>"), &[], &[]),
                rule(id("<think>"), id("x"), &[], &[]),
                rule(id("x"), id("x"), &[], &[]),
                rule(id("\n"), id("<think>"), &[], &[]),
                rule(id("\n"), id("Z"), &[], &[]).top(30.0),
                rule(id("Z"), id("<|im_end|>"), &[], &[]),
                // The same tool call repeats until the guard stops it.
                rule(id("@"), id("<tool_call>"), &[], &[]),
                rule(id("<tool_call>"), id(CALL), &[], &[]),
                rule(id(CALL), id("</tool_call>"), &[], &[]),
                rule(id("</tool_call>"), id("<tool_call>"), &[], &[]),
            ];
            let model = scripted_model(device, vocab.size, &[], &rules);
            serve_with_listener(listener, &model, &vocab.tok, cfg, Some(tx)).unwrap().1.unwrap();
        });
        Self { handle: rx.recv_timeout(Duration::from_secs(60)).unwrap(), worker: Some(worker) }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(worker) = self.worker.take() {
            let result = worker.join();
            if !thread::panicking() { result.unwrap(); }
        }
    }
}

fn request(addr: SocketAddr, method: &str, path: &str, body: &str) -> (String, String) {
    let mut socket = TcpStream::connect(addr).unwrap();
    socket.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(socket, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
    let mut text = String::new();
    socket.read_to_string(&mut text).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    (head.to_string(), body.to_string())
}

fn post(addr: SocketAddr, body: &str) -> (String, Json) {
    let (head, body) = request(addr, "POST", "/v1/chat/completions", body);
    assert!(head.starts_with("HTTP/1.1 200 "), "{head} {body}");
    (head, json::parse(&body).unwrap())
}

fn choice(reply: &Json) -> &Json {
    &reply.get("choices").unwrap().as_array().unwrap()[0]
}

fn gen_cfg(slots: usize, paged: bool, guard: bool) -> ServeConfig {
    ServeConfig {
        slots,
        ctx_size: 1024,
        default_max_tokens: 64,
        paged_kv: paged,
        metrics: true,
        arch_sampling_defaults: false,
        loop_guard: guard.then(|| LoopGuardConfig { effort_elasticity: true, ..Default::default() }),
        ..Default::default()
    }
}

#[test]
fn loop_guard_admission_and_decode_matrix() {
    assert_eq!(thought_ceiling(200, Some(EffortLevel::Low), None, 0.85), Some(64));
    assert_eq!(thought_ceiling(200, Some(EffortLevel::Medium), None, 0.85), Some(128));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Low), None, 0.85), Some(200));
    assert_eq!(thought_ceiling(1000, Some(EffortLevel::Medium), None, 0.85), Some(500));
    assert_eq!(thought_ceiling(128, Some(EffortLevel::Medium), None, 0.50), Some(64));
    assert_eq!(thought_ceiling(31, Some(EffortLevel::None), Some(1), 0.85), None);

    check_protocol_closes();

    for (device, slots, paged) in [(Device::Cpu, 1, false), (Device::Gpu, 2, false), (Device::Gpu, 2, true)] {
        let compare = |guard| {
            let server = Server::start(gen_cfg(slots, paged, guard), device);
            let addr = server.handle.local_addr();
            let responses = |logprobs| {
                let barrier = Barrier::new(slots);
                thread::scope(|scope| {
                // Scoped threads borrow the barrier for a simultaneous request to each slot.
                let workers: Vec<_> = (0..slots).map(|seed| {
                    let barrier = &barrier;
                    let fields = if logprobs { r#","logprobs":true,"top_logprobs":2"# } else { "" };
                    let body = format!(r#"{{"messages":[{{"role":"user","content":"!"}}],"cache_prompt":false,"temperature":0.7,"seed":{seed},"max_tokens":64{fields}}}"#);
                    scope.spawn(move || {
                        barrier.wait();
                        let (head, json) = post(addr, &body);
                        assert_eq!(head.contains("X-RustyMetal-LoopGuard: none"), guard, "{head}");
                        choice(&json).to_json()
                    })
                }).collect();
                workers.into_iter().map(|w| w.join().unwrap()).collect::<Vec<_>>()
                })
            };
            let plain = responses(false);
            let with_logprobs = responses(true);
            if guard {
                let (_, short) = post(addr, r#"{"messages":[{"role":"user","content":"?"}],"temperature":0,"max_tokens":8}"#);
                assert_eq!(choice(&short).get("finish_reason").and_then(Json::as_str), Some("length"));
                let (head, capped) = post(addr, r#"{"messages":[{"role":"user","content":"?"}],"temperature":0,"max_tokens":128,"grammar":"root ::= \"Z\""}"#);
                assert!(head.contains("X-RustyMetal-LoopGuard: thought_cycle"), "{head} {capped:?}");
                let message = choice(&capped).get("message").unwrap();
                assert_eq!(message.get("content").and_then(Json::as_str), Some("Z"), "{capped:?}");
                assert!(!message.get("reasoning_content").and_then(Json::as_str).unwrap().is_empty());

                let (head, capped) = request(addr, "POST", "/v1/messages",
                    r#"{"model":"rustymetal","messages":[{"role":"user","content":"?"}],"max_tokens":64,"temperature":0,"thinking":{"type":"enabled","budget_tokens":3}}"#);
                assert!(head.contains("X-RustyMetal-LoopGuard: effort_budget"), "{head} {capped}");
                assert!(capped.contains(r#""thinking":"xxx""#), "{capped}");
                assert!(capped.contains(r#""text":"Z""#), "{capped}");
                assert!(!capped.contains("</think>"), "{capped}");
            }
            (plain, with_logprobs)
        };
        assert_eq!(compare(false), compare(true), "slot count {slots}, paged {paged}");
    }
}

fn check_protocol_closes() {
    let v = Vocab::new(&[
        "<think>", "</think>", "[THINK]", "[/THINK]", "<|channel>", "<channel|>", "<turn|>",
        "<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "<|channel|>", "<|end|>",
        "<|constrain|>", "<|return|>", "<|message_thought|>", "<|message_model|>",
        "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>", "<|im_end|>",
    ], &[], None);
    let id = |s| v.id(s);
    let bytes = |s| v.tok.encode(s, false).unwrap();
    let harmony = ThoughtProtocol::Harmony {
        start_id: id("<|start|>"), channel_id: id("<|channel|>"), message_id: id("<|message|>"),
        end_id: id("<|end|>"), constrain_id: id("<|constrain|>"), drop_reasoning: false,
    };
    let muse = ThoughtProtocol::MuseAtem {
        msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: Some(id("<|eom|>")),
    };
    let inkling = ThoughtProtocol::Inkling2 {
        thought_id: id("<|message_thought|>"), model_id: id("<|message_model|>"),
        content_id: Some(id("<|content_text|>")), end_msg_id: id("<|end_message|>"),
        end_sample_id: Some(id("<|content_model_end_sampling|>")),
    };
    for (protocol, open) in [
        (ThoughtProtocol::XmlThink { prefilled_open: false }, vec![id("<think>")]),
        (ThoughtProtocol::BracketThink { prefilled_open: false }, vec![id("[THINK]")]),
        (ThoughtProtocol::GemmaChannel { open_id: id("<|channel>"), close_id: id("<channel|>") }, vec![id("<|channel>")]),
        (muse, [bytes("assistant to=self"), vec![id("<|message|>")]].concat()),
        (harmony, [vec![id("<|channel|>")], bytes("analysis"), vec![id("<|message|>")]].concat()),
        (inkling, vec![id("<|message_thought|>"), id("<|content_text|>")]),
    ] {
        let stops = default_stop_token_ids(&v.tok);
        let mut decoder = TokenStreamDecoder::new(protocol, true, Vec::new());
        let mut guard = LoopGuardState::new(LoopGuardConfig::default(), protocol, &v.tok, &stops, 200, None, Some(1)).unwrap();
        for token in open {
            assert!(!decoder.push_token(&v.tok, &stops, token).unwrap().stopped, "{protocol:?}");
        }
        assert!(decoder.is_in_thought_channel(), "{protocol:?}");
        let x = id("x");
        assert!(!decoder.push_token(&v.tok, &stops, x).unwrap().stopped);
        assert!(guard.on_token(x, decoder.is_in_thought_channel(), true).is_none(), "{protocol:?}");
        assert!(guard.on_token(x, decoder.is_in_thought_channel(), false).is_some(), "{protocol:?}");
        let close = guard.drain_forced_close(32);
        assert_eq!(close, resolve_protocol_tokens(protocol, &v.tok, &stops).close_seq);
        for token in close {
            let out = decoder.push_token(&v.tok, &stops, token).unwrap();
            assert!(!out.stopped && out.content_delta.is_empty(), "{protocol:?}");
        }
        assert_eq!(decoder.push_token(&v.tok, &stops, id("Z")).unwrap().content_delta, "Z", "{protocol:?}");
        assert!(matches!(guard.phase(), GuardPhase::AnswerOnly { .. }));
        assert!(decoder.is_in_answer_channel(), "{protocol:?}");
    }
}

const OPENAI_TOOLS: &str = r#"[{"type":"function","function":{"name":"poll","parameters":{"type":"object","properties":{"id":{"type":"integer"},"other":{"type":"integer"}}}}}]"#;

fn call_history(second_output: &str) -> String {
    let earlier = r#"{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"poll","arguments":"{\"other\":0,\"id\":42}"}}]},{"role":"tool","tool_call_id":"c1","content":"building"}"#;
    let newer = r#"{"role":"assistant","tool_calls":[{"id":"c2","type":"function","function":{"name":"poll","arguments":"{\"id\":42,\"other\":0}"}}]}"#;
    format!(r#"{earlier},{newer},{{"role":"tool","tool_call_id":"c2","content":"{second_output}"}},"#)
}

#[test]
fn loop_guard_tool_polling_wire_contract() {
    let mut cfg = gen_cfg(1, false, true);
    // The ordinary deferred SSE path can observe a duplicate found before the first delta.
    cfg.persist.context_shift = true;
    let server = Server::start(cfg, Device::Cpu);
    let addr = server.handle.local_addr();
    let chat = |history: &str, stream: bool| format!(
        r#"{{"messages":[{history}{{"role":"user","content":"@"}}],"tools":{OPENAI_TOOLS},"temperature":0,"stream":{stream}}}"#
    );
    for history in [String::new(), call_history("complete")] {
        let (head, value) = post(addr, &chat(&history, false));
        let result = choice(&value);
        assert!(head.contains("X-RustyMetal-LoopGuard: dup_tool_call"), "{head}");
        assert_eq!(result.get("finish_reason").and_then(Json::as_str), Some("tool_calls"), "{result:?}");
        let calls = result.get("message").unwrap().get("tool_calls").unwrap().as_array().unwrap();
        assert_eq!(calls.len(), 1, "{result:?}");

        let (_, stream) = request(addr, "POST", "/v1/chat/completions", &chat(&history, true));
        assert_eq!(stream.matches(r#""name":"poll""#).count(), 1, "{stream}");
        assert!(stream.contains(r#""finish_reason":"tool_calls""#), "{stream}");
        assert!(stream.ends_with("data: [DONE]\n\n"), "{stream}");
    }
    let stalled = call_history("building");
    let (head, value) = post(addr, &chat(&stalled, false));
    assert!(head.contains("X-RustyMetal-LoopGuard: dup_tool_call"), "{head}");
    assert_eq!(choice(&value).get("finish_reason").and_then(Json::as_str), Some("stop"), "{value:?}");
    let (head, stream) = request(addr, "POST", "/v1/chat/completions", &chat(&stalled, true));
    assert!(head.contains("X-RustyMetal-LoopGuard: dup_tool_call"), "{head}");
    assert!(!stream.contains(r#""name":"poll""#), "{stream}");
    assert!(stream.contains(r#""finish_reason":"stop""#), "{stream}");
    assert!(stream.ends_with("data: [DONE]\n\n"), "{stream}");

    let requests = [
        (
            "/v1/responses",
            r#"{"input":[
                {"type":"function_call","call_id":"r1","name":"poll","arguments":{"other":0,"id":42}},
                {"type":"function_call_output","call_id":"r1","output":"building"},
                {"type":"function_call","call_id":"r2","name":"poll","arguments":{"id":42,"other":0}},
                {"type":"function_call_output","call_id":"r2","output":"building"},
                {"type":"message","role":"user","content":"@"}],
                "tools":[{"type":"function","name":"poll","parameters":{"type":"object","properties":{"id":{"type":"integer"},"other":{"type":"integer"}}}}],
                "temperature":0,"max_output_tokens":64"#,
            r#""status":"completed""#,
            "event: response.completed",
        ),
        (
            "/v1/messages",
            r#"{"model":"rustymetal","messages":[
                {"role":"assistant","content":[{"type":"tool_use","id":"a1","name":"poll","input":{"other":0,"id":42}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"a1","content":"building"}]},
                {"role":"assistant","content":[{"type":"tool_use","id":"a2","name":"poll","input":{"id":42,"other":0}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"a2","content":"building"}]},
                {"role":"user","content":"@"}],
                "tools":[{"name":"poll","input_schema":{"type":"object","properties":{"id":{"type":"integer"},"other":{"type":"integer"}}}}],
                "temperature":0,"max_tokens":64"#,
            r#""stop_reason":"end_turn""#,
            "event: message_stop",
        ),
        (
            "/api/chat",
            r#"{"messages":[
                {"role":"assistant","content":"","tool_calls":[{"function":{"name":"poll","arguments":{"other":0,"id":42}}}]},
                {"role":"tool","tool_name":"poll","content":"building"},
                {"role":"assistant","content":"","tool_calls":[{"function":{"name":"poll","arguments":{"id":42,"other":0}}}]},
                {"role":"tool","tool_name":"poll","content":"building"},
                {"role":"user","content":"@"}],
                "tools":[{"type":"function","function":{"name":"poll","parameters":{"type":"object","properties":{"id":{"type":"integer"},"other":{"type":"integer"}}}}}],
                "options":{"temperature":0,"num_predict":64}"#,
            r#""done_reason":"stop""#,
            r#""done":true"#,
        ),
    ];
    for (path, fields, finish, terminal) in requests {
        for streamed in [false, true] {
            let input = format!(r#"{fields},"store":false,"stream":{streamed}}}"#);
            let (head, body) = request(addr, "POST", path, &input);
            assert!(head.contains("X-RustyMetal-LoopGuard: dup_tool_call"), "{path}: {head} {body}");
            let call_marker = match path {
                "/v1/responses" => r#""type":"function_call""#,
                "/v1/messages" => r#""type":"tool_use""#,
                _ => r#""tool_calls""#,
            };
            assert!(!body.contains(call_marker), "{path}: {body}");
            assert!(body.contains(finish), "{path}: {body}");
            if streamed { assert!(body.contains(terminal), "{path}: {body}"); }
        }
    }

    let (status, metrics) = request(addr, "GET", "/metrics", "");
    assert!(status.starts_with("HTTP/1.1 200 "), "{status}");
    assert!(metrics.lines().any(|line| line == r#"rustymetal_loop_guard_triggers_total{reason="dup_tool_call"} 12"#), "{metrics}");

    for (path, body, expected) in [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"@"}],"stream":true,"effort":7}"#, r#""effort" must be a string"#),
        ("/v1/responses", r#"{"input":"@","stream":true,"reasoning":{"effort":"bogus"}}"#, r#"unknown effort level "bogus" (expected one of: none|off|minimal|low|medium|high|max)"#),
        ("/v1/messages", r#"{"messages":[{"role":"user","content":"@"}],"max_tokens":32,"stream":true,"thinking":{"type":"enabled","budget_tokens":0}}"#, r#"thinking.budget_tokens must be >= 1 when thinking.type is "enabled""#),
        ("/api/chat", r#"{"messages":[{"role":"user","content":"@"}],"stream":true,"think":"bogus"}"#, r#"unknown effort level "bogus" (expected one of: none|off|minimal|low|medium|high|max)"#),
    ] {
        let (head, body) = request(addr, "POST", path, body);
        assert!(head.starts_with("HTTP/1.1 400 ") && head.contains("application/json"), "{head} {body}");
        let error = json::parse(&body).unwrap();
        let envelope = error.get("error").unwrap();
        let msg = if path == "/api/chat" {
            envelope.as_str()
        } else {
            assert_eq!(envelope.get("type").and_then(Json::as_str), Some("invalid_request_error"), "{body}");
            envelope.get("message").and_then(Json::as_str)
        };
        assert_eq!(msg, Some(expected), "{path}: {body}");
    }
}

#[test]
fn ollama_loop_guard_polling_after_missing_result() {
    let mut cfg = gen_cfg(1, false, true);
    cfg.persist.context_shift = true;
    let server = Server::start(cfg, Device::Cpu);
    let call = r#"{"role":"assistant","content":"","tool_calls":[{"function":{"name":"poll","arguments":{"id":42,"other":0}}}]}"#;
    for (last_output, expected_calls) in [("ready", 1), ("building", 0)] {
        let body = format!(r#"{{"messages":[{call},{call},
            {{"role":"tool","tool_name":"poll","content":"building"}},
            {call},{{"role":"tool","tool_name":"poll","content":"{last_output}"}},
            {{"role":"user","content":"@"}}],
            "tools":{OPENAI_TOOLS},"options":{{"temperature":0,"num_predict":64}},"stream":false}}"#);
        let (head, body) = request(server.handle.local_addr(), "POST", "/api/chat", &body);
        assert!(head.starts_with("HTTP/1.1 200 "), "{head} {body}");
        let reply = json::parse(&body).unwrap();
        assert_eq!(reply.get("done_reason").and_then(Json::as_str), Some("stop"), "{body}");
        let calls = reply.get("message").unwrap().get("tool_calls").and_then(Json::as_array).unwrap_or_default();
        assert_eq!(calls.len(), expected_calls, "{last_output}: {body}");
        if let Some(call) = calls.first() {
            assert_eq!(call.get("function").and_then(|f| f.get("name")).and_then(Json::as_str), Some("poll"));
        }
    }
}

#[test]
fn ollama_loop_guard_effort_precedence() {
    let server = Server::start(gen_cfg(1, false, true), Device::Cpu);
    let addr = server.handle.local_addr();
    for (path, prompt) in [
        ("/api/chat", r#""messages":[{"role":"user","content":"?"}]"#),
        ("/api/generate", r#""prompt":"?""#),
    ] {
        let body = format!(r#"{{{prompt},"effort":"low","think":"max","stream":false,"options":{{"temperature":0,"num_predict":64}}}}"#);
        let (head, body) = request(addr, "POST", path, &body);
        assert!(head.starts_with("HTTP/1.1 200 "), "{path}: {head} {body}");
        assert!(head.contains("X-RustyMetal-LoopGuard: effort_budget"), "{path}: {head} {body}");

        for (effort, expected) in [
            (r#""bogus""#, r#"unknown effort level "bogus" (expected one of: none|off|minimal|low|medium|high|max)"#),
            ("123", r#""effort" must be a string"#),
        ] {
            let body = format!(r#"{{{prompt},"effort":{effort},"think":"max","stream":true}}"#);
            let (head, body) = request(addr, "POST", path, &body);
            assert!(head.starts_with("HTTP/1.1 400 ") && head.contains("application/json"), "{path}: {head} {body}");
            let value = json::parse(&body).unwrap();
            assert_eq!(value.get("error").and_then(Json::as_str), Some(expected), "{path}: {body}");
        }
    }
}
