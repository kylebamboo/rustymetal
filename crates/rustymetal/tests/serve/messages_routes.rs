//! Integration tests for canonical `/v1/messages`, alias `/messages`, `count_tokens` distinctions,
//! and unknown/method routes under normal, `--embeddings`, and overloaded ingress (single-model
//! and multi-model router).

use super::core::{build_chatml_tokenizer, build_tiny_model};
use rustymetal::Device;
use rustymetal::json::{self, Json};
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig, ShutdownHandle,
    serve_router_preloaded, serve_with_listener,
};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const IO_TIMEOUT: Duration = Duration::from_secs(10);

fn open_http(addr: SocketAddr, method: &str, path: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
    s.set_write_timeout(Some(IO_TIMEOUT)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    s
}

fn raw_http(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String, String) {
    read_http_response(open_http(addr, method, path, body))
}

fn read_http_response(mut s: TcpStream) -> (u16, String, String) {
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap_or((&resp, ""));
    let code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (code, head.to_string(), payload.to_string())
}

fn raw_oversized_content_length(addr: SocketAddr, method: &str, path: &str) -> (u16, Json) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(IO_TIMEOUT)).unwrap();
    s.set_write_timeout(Some(IO_TIMEOUT)).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 33554433\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (code, json::parse(payload).unwrap())
}

fn assert_anthropic_error(body: &Json, expected_type: &str, expected_msg_substr: &str) {
    assert_eq!(body.get("type").and_then(Json::as_str), Some("error"), "{body:?}");
    let err = body.get("error").unwrap();
    assert_eq!(err.get("type").and_then(Json::as_str), Some(expected_type), "{body:?}");
    assert!(err.get("code").is_none(), "Anthropic envelope must not carry OpenAI error.code: {body:?}");
    let msg = err.get("message").and_then(Json::as_str).unwrap();
    assert!(msg.contains(expected_msg_substr), "expected {expected_msg_substr:?} in {msg:?}");
}

fn assert_openai_error(body: &Json, expected_code: u64, expected_type: &str, expected_msg_substr: &str) {
    assert!(body.get("type").is_none(), "OpenAI envelope must not carry top-level type: {body:?}");
    let err = body.get("error").unwrap();
    assert_eq!(err.get("code").and_then(Json::as_u64), Some(expected_code), "{body:?}");
    assert_eq!(err.get("type").and_then(Json::as_str), Some(expected_type), "{body:?}");
    let msg = err.get("message").and_then(Json::as_str).unwrap();
    assert!(msg.contains(expected_msg_substr), "expected {expected_msg_substr:?} in {msg:?}");
}

fn spawn_single(cfg: ServeConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build_tiny_model(Device::Cpu);
        let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv_timeout(IO_TIMEOUT).expect("single-model serve did not start"), jh)
}

fn spawn_router_single(slots: usize, max_queue_depth: usize) -> (RouterShutdownHandle, std::thread::JoinHandle<()>) {
    let serve = ServeConfig {
        port: 0,
        slots,
        ctx_size: 256,
        prefill_chunk: 16,
        default_max_tokens: 32,
        alias: "alpha".into(),
        reasoning_split: false,
        metrics: true,
        max_queue_depth,
        ..ServeConfig::default()
    };
    let mut entry = ModelEntryConfig::from_serve("alpha", None, serve);
    entry.device = Device::Cpu;
    entry.max_queue_depth = max_queue_depth;
    let pre = vec![PreloadedModel {
        cfg: entry,
        model: build_tiny_model(Device::Cpu),
        draft: None,
        tok: build_chatml_tokenizer(),
    }];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let (_, res) = serve_router_preloaded(listener, RouterConfig::default(), pre, vec![], Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn wait_until(what: &str, limit: Duration, mut pred: impl FnMut() -> bool) {
    let deadline = Instant::now() + limit;
    while !pred() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn read_sse_status(stream: TcpStream, request: &str) -> BufReader<TcpStream> {
    // Force the status line to span multiple reads, even when TCP delivers it in one segment.
    let mut reader = BufReader::with_capacity(8, stream);
    let mut status = String::new();
    reader
        .read_line(&mut status)
        .unwrap_or_else(|err| panic!("{request}: reading SSE status: {err}"));
    assert!(status.starts_with("HTTP/1.1 200 ") && status.ends_with("\r\n"), "{request}: {status:?}");
    reader
}

fn release_sse(mut reader: BufReader<TcpStream>, request: &str) {
    // Send FIN to the disconnect watcher, then wait for the server to close its side.
    // Reading to EOF lets the generation worker return its ingress permit before the next probe.
    reader.get_ref().shutdown(Shutdown::Write).unwrap();
    io::copy(&mut reader, &mut io::sink())
        .unwrap_or_else(|err| panic!("{request}: waiting for SSE worker to return: {err}"));
}

fn generation_load(addr: SocketAddr) -> (u64, u64, u64) {
    let (code, _, metrics) = raw_http(addr, "GET", "/metrics", "");
    assert_eq!(code, 200, "GET /metrics: {metrics}");
    let metric = |name: &str| {
        let prefix = format!("rustymetal:{name} ");
        metrics
            .lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("/metrics missing {name}"))
            .parse::<u64>()
            .unwrap()
    };
    (metric("requests_processing"), metric("requests_deferred"), metric("requests_completed_total"))
}

#[test]
fn single_model_messages_routes_normal_embeddings_only_and_video_refusal() {
    let (h, jh) = spawn_single(ServeConfig {
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 16,
        alias: "tiny".into(),
        reasoning_split: false,
        ..ServeConfig::default()
    });
    let addr = h.local_addr();
    let msg_body = r#"{"model":"tiny","max_tokens":2,"temperature":0.0,"messages":[{"role":"user","content":"hi"}]}"#;
    let count_body = r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}]}"#;
    let video_body = r#"{"model":"tiny","max_tokens":2,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"video/mp4","data":"AAAA"}}]}]}"#;

    // Canonical + alias messages both succeed with Anthropic message envelope.
    for path in ["/v1/messages", "/messages"] {
        let (code, _, payload) = raw_http(addr, "POST", path, msg_body);
        assert_eq!(code, 200, "POST {path}: {payload}");
        let body = json::parse(&payload).unwrap();
        assert_eq!(body.get("type").and_then(Json::as_str), Some("message"), "POST {path}: {body:?}");
    }

    // count_tokens canonical + alias return input_tokens.
    for path in ["/v1/messages/count_tokens", "/messages/count_tokens"] {
        let (code, _, payload) = raw_http(addr, "POST", path, count_body);
        assert_eq!(code, 200, "POST {path}: {payload}");
        let body = json::parse(&payload).unwrap();
        assert!(body.get("input_tokens").and_then(Json::as_u64).unwrap() > 0);
    }

    // Unknown routes and GET on messages routes return 404 with OpenAI error envelope.
    for (method, path) in [
        ("GET", "/v1/messages"),
        ("GET", "/messages"),
        ("GET", "/v1/messages/count_tokens"),
        ("POST", "/v1/messages/unknown"),
        ("POST", "/messages/unknown"),
    ] {
        let (code, _, payload) = raw_http(addr, method, path, "");
        assert_eq!(code, 404, "{method} {path}: {payload}");
        assert_openai_error(&json::parse(&payload).unwrap(), 404, "not_found_error", path);
    }

    // Unsupported methods return 405 with OpenAI error envelope; OPTIONS returns 204 CORS preflight.
    for (method, path) in [
        ("PUT", "/v1/messages"),
        ("PUT", "/messages"),
        ("DELETE", "/v1/messages/count_tokens"),
    ] {
        let (code, _, payload) = raw_http(addr, method, path, "");
        assert_eq!(code, 405, "{method} {path}: {payload}");
        assert_openai_error(&json::parse(&payload).unwrap(), 405, "invalid_request_error", method);
    }
    for path in ["/v1/messages", "/messages", "/v1/messages/count_tokens"] {
        let (code, _, _) = raw_http(addr, "OPTIONS", path, "");
        assert_eq!(code, 204, "OPTIONS {path}");
    }

    // 413 PayloadTooLarge envelope matches Anthropic on the 4 POST messages routes and OpenAI elsewhere.
    for path in ["/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens"] {
        let (code, body) = raw_oversized_content_length(addr, "POST", path);
        assert_eq!(code, 413, "413 POST {path}");
        assert_anthropic_error(&body, "invalid_request_error", "32 MiB");
    }
    for (method, path) in [("GET", "/v1/messages"), ("POST", "/v1/messages/unknown")] {
        let (code, body) = raw_oversized_content_length(addr, method, path);
        assert_eq!(code, 413, "413 {method} {path}");
        assert_openai_error(&body, 413, "invalid_request_error", "32 MiB");
    }

    // Encoded video refusal preserves 400 Anthropic envelope on canonical, alias, and count_tokens.
    for path in ["/v1/messages", "/messages", "/v1/messages/count_tokens", "/messages/count_tokens"] {
        let (code, _, payload) = raw_http(addr, "POST", path, video_body);
        assert_eq!(code, 400, "video POST {path}: {payload}");
        assert_anthropic_error(&json::parse(&payload).unwrap(), "invalid_request_error", "video_frames");
    }

    h.shutdown();
    jh.join().unwrap();

    // --embeddings server refuses both /v1/messages and /messages with 400 Anthropic envelope.
    let (eh, ejh) = spawn_single(ServeConfig {
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 16,
        alias: "tiny".into(),
        embeddings_only: true,
        ..ServeConfig::default()
    });
    for path in ["/v1/messages", "/messages"] {
        let (code, _, payload) = raw_http(eh.local_addr(), "POST", path, msg_body);
        assert_eq!(code, 400, "embeddings-only POST {path}: {payload}");
        assert_anthropic_error(
            &json::parse(&payload).unwrap(),
            "invalid_request_error",
            "server started with --embeddings",
        );
    }
    eh.shutdown();
    ejh.join().unwrap();
}

#[test]
fn router_and_single_model_messages_routes_under_overloaded_ingress() {
    // --- Part 1: Multi-model router (normal + overloaded generation lane) ---
    let (h, jh) = spawn_router_single(1, 1);
    let addr = h.local_addr();
    let msg_body = r#"{"model":"alpha","max_tokens":2,"temperature":0.0,"messages":[{"role":"user","content":"hi"}]}"#;
    let count_body = r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}]}"#;

    for path in ["/v1/messages", "/messages"] {
        let (code, _, payload) = raw_http(addr, "POST", path, msg_body);
        assert_eq!(code, 200, "router normal POST {path}: {payload}");
        assert_eq!(json::parse(&payload).unwrap().get("type").and_then(Json::as_str), Some("message"));
    }
    for path in ["/v1/messages/count_tokens", "/messages/count_tokens"] {
        let (code, _, payload) = raw_http(addr, "POST", path, count_body);
        assert_eq!(code, 200, "router normal POST {path}: {payload}");
        assert!(json::parse(&payload).unwrap().get("input_tokens").and_then(Json::as_u64).unwrap() > 0);
    }

    // Saturate the router's generation lane (1 slot + 1 queue = 2 workers).
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let (entered_tx, release_rx) = (Mutex::new(entered_tx), Mutex::new(release_rx));
    let hits = Arc::new(AtomicUsize::new(0));
    h.router().set_step_hook(Arc::new(move |alias| {
        if alias == "alpha" && hits.fetch_add(1, Ordering::AcqRel) == 1 {
            let _ = entered_tx.lock().unwrap().send(());
            let _ = release_rx.lock().unwrap().recv_timeout(Duration::from_secs(30));
        }
    }));

    let chat_body = r#"{"model":"alpha","messages":[{"role":"user","content":"one"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
    let r1 = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", chat_body));
    entered_rx.recv_timeout(Duration::from_secs(15)).expect("alpha never reached step hook");
    let r2 = std::thread::spawn(move || raw_http(addr, "POST", "/v1/chat/completions", chat_body));
    wait_until("request 2 queued in alpha", Duration::from_secs(10), || {
        h.router().get_handle("alpha").unwrap().metrics_snapshot().2.queue_depth >= 1
    });

    // Under overloaded ingress: canonical + alias return 429 + Retry-After: 1 + Anthropic envelope.
    for path in ["/v1/messages", "/messages"] {
        let (code, head, payload) = raw_http(addr, "POST", path, msg_body);
        assert_eq!(code, 429, "router overloaded POST {path}: {payload}");
        assert!(head.contains("Retry-After: 1"), "router overloaded {path}: {head}");
        assert_anthropic_error(&json::parse(&payload).unwrap(), "rate_limit_error", "full");
    }
    // count_tokens stays on Control lane and succeeds with 200 even while generation is saturated.
    for path in ["/v1/messages/count_tokens", "/messages/count_tokens"] {
        let (code, _, payload) = raw_http(addr, "POST", path, count_body);
        assert_eq!(code, 200, "router overloaded POST {path}: {payload}");
        assert!(json::parse(&payload).unwrap().get("input_tokens").and_then(Json::as_u64).unwrap() > 0);
    }
    // Unknown routes and non-POST methods still hit Control lane with 404 / 405 / 204.
    for (method, path) in [
        ("POST", "/v1/messages/unknown"),
        ("POST", "/messages/unknown"),
        ("GET", "/v1/messages"),
        ("GET", "/messages"),
    ] {
        let (code, _, payload) = raw_http(addr, method, path, "");
        assert_eq!(code, 404, "router overloaded {method} {path}: {payload}");
        assert_openai_error(&json::parse(&payload).unwrap(), 404, "not_found_error", path);
    }
    for path in ["/v1/messages", "/messages"] {
        let (code, _, payload) = raw_http(addr, "PUT", path, "");
        assert_eq!(code, 405, "router overloaded PUT {path}: {payload}");
        assert_openai_error(&json::parse(&payload).unwrap(), 405, "invalid_request_error", "PUT");
        let (opt_code, _, _) = raw_http(addr, "OPTIONS", path, "");
        assert_eq!(opt_code, 204, "router overloaded OPTIONS {path}");
    }

    release_tx.send(()).unwrap();
    assert_eq!(r1.join().unwrap().0, 200);
    assert_eq!(r2.join().unwrap().0, 200);
    h.shutdown();
    jh.join().unwrap();

    // --- Part 2: Single-model server under overloaded generation lane ---
    struct StopSingle(ShutdownHandle);
    impl Drop for StopSingle {
        fn drop(&mut self) {
            self.0.shutdown();
        }
    }
    let (sh, sjh) = spawn_single(ServeConfig {
        slots: 1,
        ctx_size: 2048,
        prefill_chunk: 16,
        default_max_tokens: 64,
        alias: "tiny".into(),
        reasoning_split: false,
        max_queue_depth: 1,
        metrics: true,
        ..ServeConfig::default()
    });
    let server = StopSingle(sh);
    let addr = server.0.local_addr();
    for load_threads in [0, 2] {
        std::thread::scope(|scope| {
            let _stop_load: Vec<_> = (0..load_threads)
                .map(|_| {
                    let (started_tx, started_rx) = mpsc::channel();
                    let (stop, stop_rx) = mpsc::channel::<()>();
                    scope.spawn(move || {
                        started_tx.send(()).unwrap();
                        while stop_rx.try_recv() == Err(mpsc::TryRecvError::Empty) {
                            std::hint::spin_loop();
                        }
                    });
                    started_rx.recv_timeout(IO_TIMEOUT).unwrap();
                    stop
                })
                .collect();
            for paths in [["/v1/messages", "/messages"], ["/messages", "/v1/messages"]] {
                exercise_single_messages_overload(addr, paths, load_threads);
            }
        });
    }
    drop(server);
    wait_until("single-model server to shut down after drain", IO_TIMEOUT, || sjh.is_finished());
    sjh.join().unwrap();
}

fn exercise_single_messages_overload(addr: SocketAddr, paths: [&str; 2], load_threads: usize) {
    let scenario = format!("single model, {load_threads} CPU load threads, {} first", paths[0]);
    let long_body = r#"{"stream":true,"temperature":0.0,"max_tokens":1500,"prompt":"hello world"}"#;
    let tiny_msg = r#"{"model":"tiny","max_tokens":2,"messages":[{"role":"user","content":"hi"}]}"#;
    let tiny_count = r#"{"model":"tiny","messages":[{"role":"user","content":"hi"}]}"#;
    let wait_for_idle = || {
        wait_until(&format!("{scenario}: generation to drain"), IO_TIMEOUT, || {
            let (active, queued, _) = generation_load(addr);
            (active, queued) == (0, 0)
        });
    };
    wait_for_idle();
    let (_, _, completed) = generation_load(addr);
    let wait_for_blockers = |expected_queued| {
        wait_until(&format!("{scenario}: one active and {expected_queued} queued blockers"), IO_TIMEOUT, || {
            let (active, queued, now_completed) = generation_load(addr);
            assert_eq!(now_completed, completed, "{scenario}: a blocker finished before saturation");
            (active, queued) == (1, expected_queued)
        });
    };
    let first = read_sse_status(
        open_http(addr, "POST", "/v1/completions", long_body),
        &format!("{scenario}: first blocker"),
    );
    // SSE headers can flush before admission. Wait for the slot before filling the queue.
    wait_for_blockers(0);
    let second = open_http(addr, "POST", "/v1/completions", long_body);
    wait_for_blockers(1);

    let probe_while_full = |path: &str, body: &str| {
        let full = (1, 1, completed);
        assert_eq!(generation_load(addr), full, "{scenario}: lost a blocker before POST {path} (active, queued, completed)");
        let response = raw_http(addr, "POST", path, body);
        assert_eq!(generation_load(addr), full, "{scenario}: lost a blocker during POST {path} (active, queued, completed)");
        response
    };
    for path in paths {
        let (code, head, payload) = probe_while_full(path, tiny_msg);
        assert_eq!(code, 429, "{scenario}: saturated POST {path}: {payload}");
        let retry_after = head
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find_map(|(name, value)| name.eq_ignore_ascii_case("Retry-After").then(|| value.trim()));
        assert_eq!(retry_after, Some("1"), "{scenario}: saturated POST {path}: {head}");
        // The model queue can also return 429. Require the ingress-specific error message.
        assert_anthropic_error(&json::parse(&payload).unwrap(), "rate_limit_error", "server generation queue is full");
    }
    for path in paths.map(|path| format!("{path}/count_tokens")) {
        let (code, _, payload) = probe_while_full(&path, tiny_count);
        assert_eq!(code, 200, "{scenario}: saturated POST {path}: {payload}");
        assert!(json::parse(&payload).unwrap().get("input_tokens").and_then(Json::as_u64).unwrap() > 0);
    }
    for path in paths.map(|path| format!("{path}/unknown")) {
        let (code, _, payload) = probe_while_full(&path, "");
        assert_eq!(code, 404, "{scenario}: saturated POST {path}: {payload}");
        assert_openai_error(&json::parse(&payload).unwrap(), 404, "not_found_error", &path);
    }

    release_sse(first, &format!("{scenario}: first blocker"));
    let second = read_sse_status(second, &format!("{scenario}: second blocker"));
    wait_until(&format!("{scenario}: second blocker to occupy the slot alone"), IO_TIMEOUT, || {
        let (active, queued, _) = generation_load(addr);
        (active, queued) == (1, 0)
    });
    let (_, _, completed) = generation_load(addr);
    // The freed worker can queue the next Messages request while the second blocker holds the slot.
    let path = paths[0];
    let accepted = open_http(addr, "POST", path, tiny_msg);
    wait_until(&format!("{scenario}: POST {path} to queue after releasing one worker"), IO_TIMEOUT, || {
        let (active, queued, now_completed) = generation_load(addr);
        assert_eq!((active, now_completed), (1, completed), "{scenario}: remaining blocker finished before POST {path} queued");
        queued == 1
    });
    release_sse(second, &format!("{scenario}: second blocker"));
    assert_message_response(read_http_response(accepted), &format!("{scenario}: POST {path} admitted after releasing one worker"));

    wait_for_idle();
    for path in paths {
        assert_message_response(raw_http(addr, "POST", path, tiny_msg), &format!("{scenario}: idle POST {path}"));
    }
    wait_for_idle();
}

fn assert_message_response((code, _, payload): (u16, String, String), request: &str) {
    assert_eq!(code, 200, "{request}: {payload}");
    let body = json::parse(&payload).unwrap();
    assert_eq!(body.get("type").and_then(Json::as_str), Some("message"), "{request}: {body:?}");
    assert_eq!(body.get("role").and_then(Json::as_str), Some("assistant"), "{request}: {body:?}");
}
