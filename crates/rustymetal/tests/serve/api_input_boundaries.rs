use super::core::build_tiny_model;
use super::request_boundaries::{TestServer, assert_error_body};
use rustymetal::Device;
use rustymetal::json::Json;
use rustymetal::serve::ServeConfig;

fn server() -> TestServer {
    let config = ServeConfig {
        slots: 1,
        ctx_size: 256,
        default_max_tokens: 4,
        ..Default::default()
    };
    TestServer::start(build_tiny_model(Device::Cpu), config)
}

#[test]
fn ollama_rejects_invalid_request_shapes_before_allowing_retries() {
    let server = server();
    for (path, body, diagnostic) in [
        ("/api/chat", b"{".as_slice(), "invalid JSON"),
        ("/api/generate", b"{\"prompt\":\"\xff\"}".as_slice(), "not valid UTF-8"),
        (
            "/api/chat",
            br#"{"messages":{},"stream":false}"#.as_slice(),
            "non-array \"messages\"",
        ),
        (
            "/api/chat",
            br#"{"messages":[{"role":"observer","content":"hi"}]}"#.as_slice(),
            "unsupported role",
        ),
        (
            "/api/chat",
            br#"{"messages":[{"role":"user","content":[{"type":"audio","data":"AA=="}]}]}"#.as_slice(),
            "multimodal content part type",
        ),
        (
            "/api/chat",
            br#"{"messages":[{"role":"user","content":"hi"}],"tools":true}"#.as_slice(),
            "must be an array",
        ),
        (
            "/api/chat",
            br#"{"messages":[{"role":"user","content":"hi"}],"options":[]}"#.as_slice(),
            "\"options\" must be a JSON object",
        ),
        (
            "/api/generate",
            br#"{"prompt":"hi","think":"extreme"}"#.as_slice(),
            "\"think\" must be a boolean",
        ),
        (
            "/api/generate",
            br#"{"prompt":"hi","options":{"num_predict":1.25}}"#.as_slice(),
            "options.num_predict must be an integer",
        ),
        (
            "/api/generate",
            br#"{"prompt":"hi","options":{"num_predict":-3}}"#.as_slice(),
            "options.num_predict must be >= 0, -1, or -2",
        ),
        (
            "/api/generate",
            br#"{"prompt":"hi","format":"yaml"}"#.as_slice(),
            "\"format\" must be",
        ),
        (
            "/api/embed",
            br#"{"input":["hi",4]}"#.as_slice(),
            "\"input\" array items must be strings",
        ),
        (
            "/api/embed",
            br#"{"input":[]}"#.as_slice(),
            "\"input\" array must not be empty",
        ),
    ] {
        let (status, reply) = server.request("POST", path, body);
        assert_eq!(status, 400, "{path} {reply:?}");
        let message = reply.get("error").and_then(Json::as_str).unwrap();
        assert!(message.contains(diagnostic), "expected {diagnostic:?}, got {message:?}");
    }
    let (status, health) = server.request("GET", "/health", b"");
    assert_eq!(status, 200);
    assert_eq!(health.get("status").and_then(Json::as_str), Some("ok"));

    let chat = br#"{"messages":[{"role":"user","content":"hi"}],"stream":false,
        "options":{"num_predict":1,"max_tokens":5,"stream":true,"temperature":0}}"#;
    let (status, reply) = server.request("POST", "/api/chat", chat);
    assert_eq!(status, 200, "{reply:?}");
    assert_eq!(reply.get("done").and_then(Json::as_bool), Some(true));
    assert_eq!(reply.get("eval_count").and_then(Json::as_u64), Some(1));

    let (status, reply) = server.request("POST", "/api/embed", br#"{"input":["hi","there"]}"#);
    assert_eq!(status, 200, "{reply:?}");
    let rows = reply.get("embeddings").and_then(Json::as_array).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(
        rows.iter()
            .all(|row| row.as_array().is_some_and(|values| values.len() == 32))
    );
}

#[test]
fn responses_and_input_tokens_share_refusals_and_accept_the_same_valid_history() {
    let server = server();
    let retry = br#"{"input":[{"role":"user","content":"lookup"},
        {"type":"function_call","call_id":"call_0","name":"lookup","arguments":{"key":"x"}},
        {"type":"function_call_output","call_id":"call_0","output":"found"}],
        "stream":false,"max_output_tokens":1,"temperature":0}"#;
    let counter = "/v1/responses/input_tokens";
    let before = server.request("POST", counter, retry);
    assert_eq!(before.0, 200, "{:?}", before.1);
    let count = before.1.get("input_tokens").and_then(Json::as_u64).unwrap();
    assert!((1..=255).contains(&count));

    for (body, diagnostic) in [
        (b"{\"input\":".as_slice(), "invalid JSON"),
        (br#"[]"#.as_slice(), "request body must be a JSON object"),
        (br#"{"input":"hi","input":"again"}"#.as_slice(), "duplicate key"),
        (
            br#"{"input":"hi","instructions":[]}"#.as_slice(),
            "\"instructions\" must be a string",
        ),
        (
            br#"{"input":[{"role":"tool","content":"hi"}]}"#.as_slice(),
            "unsupported role",
        ),
        (
            br#"{"input":[{"type":"file","name":"fixture"}]}"#.as_slice(),
            "unsupported item type",
        ),
        (
            br#"{"input":[{"type":"function_call","name":"lookup","arguments":"{}"}]}"#.as_slice(),
            "missing string \"call_id\"",
        ),
        (
            br#"{"input":[{"type":"function_call","call_id":"call_0","name":"lookup","arguments":[]} ]}"#.as_slice(),
            "missing string \"arguments\"",
        ),
        (
            br#"{"input":[{"type":"function_call_output","call_id":"call_0","output":{}}]}"#.as_slice(),
            ".output must be a string or an array",
        ),
        (
            br#"{"input":"hi","tools":[{"type":"unsupported"}]}"#.as_slice(),
            "only \"function\" tools",
        ),
        (
            br#"{"input":"hi","text":{"format":{"type":"json_schema"}}}"#.as_slice(),
            "\"text.format.schema\" is required",
        ),
        (
            br#"{"input":"hi","max_output_tokens":-1}"#.as_slice(),
            "\"max_tokens\" must be a non-negative integer",
        ),
        (
            br#"{"input":"hi","reasoning":{"effort":2}}"#.as_slice(),
            "\"reasoning.effort\" must be a string",
        ),
    ] {
        for path in ["/v1/responses", counter] {
            let (status, reply) = server.request("POST", path, body);
            assert_eq!(status, 400, "{path} {reply:?}");
            assert_error_body(&reply, diagnostic);
        }
    }
    assert_eq!(server.request("POST", counter, retry), before);
    let (status, reply) = server.request("POST", "/v1/responses", retry);
    assert_eq!(status, 200, "{reply:?}");
    assert_eq!(reply.get("object").and_then(Json::as_str), Some("response"));
    let usage = reply.get("usage").unwrap();
    assert_eq!(usage.get("input_tokens").and_then(Json::as_u64), Some(count));
    assert_eq!(usage.get("output_tokens").and_then(Json::as_u64), Some(1));
}
