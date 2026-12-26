use super::core::{build_chatml_tokenizer, build_tiny_model};
use super::request_boundaries::{TestServer, assert_error_body};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::Gguf;
use rustymetal::json::{self, Json};
use rustymetal::lora::Module;
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::MAX_HEADER_BYTES;
use rustymetal::serve::wsp_mount::precheck_serve_wsp_patch;
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::wsp::{
    DiscoverRegion, EditModule, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata,
    LowRankEditTarget, LowRankEditV1, WspPatchKind, WspScaleArgs, save_lowrank_edit_v1_atomic,
};
use rustymetal::{Device, Error};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn config() -> ServeConfig {
    ServeConfig {
        slots: 1,
        ctx_size: 128,
        mtp_draft_k: Some(0),
        default_max_tokens: 4,
        ..Default::default()
    }
}

fn server() -> TestServer {
    TestServer::start(build_tiny_model(Device::Cpu), config())
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tiny/model.gguf")
}

fn header_bytes(header: &str) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes
}

#[test]
fn wsp_precheck_rejects_missing_and_malformed_patch_headers() {
    let dir = TmpPath::dir("serve-wsp-boundary", "headers");
    let model_path = fixture();
    let precheck = |path: &Path| {
        precheck_serve_wsp_patch(&model_path, path, &WspScaleArgs::default(), false, false)
    };
    let missing = dir.join("missing.safetensors");
    assert!(matches!(precheck(&missing), Err(Error::Io(_))));

    let path = dir.join("patch.safetensors");
    for (bytes, diagnostic) in [
        (vec![0; 7], "shorter than the 8-byte header length"),
        (8u64.to_le_bytes().to_vec(), "header extends past the end"),
        (
            ((MAX_HEADER_BYTES + 1) as u64).to_le_bytes().to_vec(),
            "bytes exceeds",
        ),
        (header_bytes("{"), "header:"),
        (
            header_bytes(
                r#"{"__metadata__":{"rustymetal.format":"wsp-lowrank-edit-v1","rustymetal.format":"other"}}"#,
            ),
            "duplicate key",
        ),
    ] {
        fs::write(&path, bytes).unwrap();
        let err = precheck(&path).unwrap_err();
        assert!(
            matches!(&err, Error::Format(m) if m.contains(diagnostic)),
            "{err}"
        );
    }

    let link = dir.join("link.safetensors");
    std::os::unix::fs::symlink(&missing, &link).unwrap();
    assert!(matches!(precheck(&link), Err(Error::Io(_))));
    fs::remove_file(&link).unwrap();
    std::os::unix::fs::symlink(dir.join("."), &link).unwrap();
    assert!(
        matches!(precheck(&link), Err(Error::Format(m)) if m.contains("regular safetensors file"))
    );
}

fn write_edit(path: &Path, layer: usize, in_f: usize, out_f: usize) {
    let name = format!("layer{layer}.self_attn.o_proj");
    let region = DiscoverRegion::Loop;
    let edit = LowRankEditV1 {
        meta: LowRankEditMetadata {
            format: LOWRANK_EDIT_FORMAT_VERSION.into(),
            w0_sha256: "a".repeat(64),
            rank: 1,
            targets: [(name.clone(), region)].into(),
            model_arch: "glm_loop".into(),
            exec_mode: "exact".into(),
            harmful_sha256: "b".repeat(64),
            benign_sha256: "c".repeat(64),
            tokenizer_sha256: "d".repeat(64),
        },
        targets: vec![LowRankEditTarget {
            name,
            layer,
            module: EditModule::AttnOut,
            region,
            out_features: out_f,
            in_features: in_f,
            rank: 1,
            p_f32: vec![0.25; out_f],
            q_f32: vec![-0.5; in_f],
        }],
    };
    save_lowrank_edit_v1_atomic(path, &edit, &[]).unwrap();
}

fn mount_config(model_path: &Path, patch: &Path, gain: f64) -> ServeConfig {
    ServeConfig {
        wsp_patch: Some(patch.into()),
        wsp_model_path: Some(model_path.into()),
        wsp_scales: WspScaleArgs {
            scale: Some(gain),
            ..Default::default()
        },
        ..config()
    }
}

fn assert_startup_refused(model: &LlamaModel, cfg: ServeConfig, diagnostic: &str) {
    // A failed adapter check must win over this later startup step, which cannot succeed.
    let dir = TmpPath::dir("serve-wsp-boundary", "startup");
    let blocker = dir.join("not-a-directory");
    fs::write(&blocker, b"").unwrap();
    let mut cfg = cfg;
    cfg.persist.slot_save_path = Some(blocker.join("slots"));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let result = serve_with_listener(listener, model, &build_chatml_tokenizer(), cfg, None);
    let err = result
        .err()
        .expect("malformed startup unexpectedly succeeded");
    assert!(
        err.to_string().contains(diagnostic),
        "expected {diagnostic:?}, got {err}"
    );
    assert!(!model.wsp_mutated());
    assert_eq!(model.wsp_patch_digest(), None);
    assert!(model.adapter.is_none());
}

#[test]
fn wsp_mount_refusals_leave_a_base_model_available_for_mount_and_remount() {
    let dir = TmpPath::dir("serve-wsp-boundary", "mount");
    let model_path = fixture();
    let load = || {
        Gguf::open(&model_path, Device::Cpu)
            .unwrap()
            .load_model()
            .unwrap()
    };
    let model = load();
    let (in_f, out_f) = Module::OutProj.dims_for_model(&model, 0);
    let valid = dir.join("valid.safetensors");
    write_edit(&valid, 0, in_f, out_f);
    let link = dir.join("link.safetensors");
    std::os::unix::fs::symlink(&valid, &link).unwrap();
    assert_eq!(
        precheck_serve_wsp_patch(&model_path, &link, &WspScaleArgs::default(), false, false)
            .unwrap(),
        WspPatchKind::LowRankEditV1
    );
    assert_startup_refused(&model, mount_config(&model_path, &link, f64::NAN), "finite");
    assert_startup_refused(
        &model,
        mount_config(&model_path, &link, f64::MAX),
        "--wsp-loop-scale must be finite",
    );

    let invalid = dir.join("invalid.safetensors");
    let glm = model.glm5.as_ref().unwrap();
    assert!(glm.mtp.is_none());
    write_edit(&invalid, glm.layers.len(), in_f, out_f);
    let mut require_mtp_target = mount_config(&model_path, &invalid, 0.0);
    // Explicitly disabling MTP permits the overlay to omit targets for unloaded blocks.
    require_mtp_target.mtp_draft_k = None;
    assert_startup_refused(
        &model,
        require_mtp_target,
        "requires loaded GLM-5 MTP block 0",
    );
    write_edit(&invalid, 0, in_f + 1, out_f);
    for gain in [0.0, 1.0] {
        assert_startup_refused(
            &model,
            mount_config(&model_path, &invalid, gain),
            "do not fit model",
        );
    }

    for (base_model, cfg, mounted) in [
        (model, mount_config(&model_path, &link, 0.5), true),
        (load(), config(), false),
        (load(), mount_config(&model_path, &valid, 0.5), true),
    ] {
        let server = TestServer::start(base_model, cfg);
        assert_eq!(
            server.request("GET", "/lora-adapters", b""),
            (200, Json::Array(vec![]))
        );
        let (status, result) = server.request("POST", "/lora-adapters", b"[]");
        if mounted {
            assert_eq!(status, 400);
            assert_error_body(
                &result,
                "cannot be modified while a wsp-lowrank-edit-v1 --wsp-patch overlay is active",
            );
        } else {
            assert_eq!(status, 200);
            assert_eq!(result.get("success").and_then(Json::as_bool), Some(true));
        }
        assert_eq!(
            server.request("GET", "/lora-adapters", b""),
            (200, Json::Array(vec![]))
        );
        assert_eq!(server.request("GET", "/health", b"").0, 200);
    }
}

#[test]
fn responses_validates_history_and_state_fields_on_both_routes() {
    let server = server();
    for path in ["/v1/responses", "/v1/responses/input_tokens"] {
        let (status, reply) = server.request(
            "POST", path, br#"{"input":"hi","previous_response_id":"resp_unknown"}"#,
        );
        assert_eq!(status, 404, "{path}: {reply:?}");
        assert_error_body(&reply, "\"previous_response_id\"");
        for (body, diagnostic) in [
            (
                r#"{"input":"hi","previous_response_id":42}"#,
                "\"previous_response_id\"",
            ),
            (r#"{"input":"hi","conversation":{}}"#, "\"conversation\""),
            (r#"{"input":[]}"#, "array must not be empty"),
            (r#"{"input":[false]}"#, "input[0] must be an object"),
            (
                r#"{"input":[{"type":"function_call_output","call_id":42,"output":"ok"}]}"#,
                "missing string \"call_id\"",
            ),
            (
                r#"{"input":[{"type":"function_call_output","call_id":"c","output":false}]}"#,
                ".output must be a string or an array",
            ),
            (
                r#"{"input":[{"role":"user","content":"hi","id":"one","id":"two"}]}"#,
                "duplicate key",
            ),
            (
                r#"{"input":"hi","max_output_tokens":1.5}"#,
                "\"max_tokens\" must be a non-negative integer",
            ),
            (
                r#"{"input":"hi","max_output_tokens":18446744073709551616}"#,
                "\"max_tokens\" must be a non-negative integer",
            ),
        ] {
            let (status, reply) = server.request("POST", path, body.as_bytes());
            assert_eq!(status, 400, "{path} {body}: {reply:?}");
            assert_error_body(&reply, diagnostic);
        }
    }
    let input = br#"{"input":"hi","previous_response_id":null}"#;
    let (status, reply) = server.request("POST", "/v1/responses/input_tokens", input);
    assert_eq!(status, 200, "{reply:?}");
    assert!(reply.get("input_tokens").and_then(Json::as_u64).unwrap() >= 2);
}

#[test]
fn responses_counts_an_overlong_prompt_but_refuses_to_generate_it() {
    let server = server();
    let body = format!(
        r#"{{"input":"{}","truncation":"disabled","max_output_tokens":1}}"#,
        "x ".repeat(128)
    );
    let (status, counted) = server.request("POST", "/v1/responses/input_tokens", body.as_bytes());
    assert_eq!(status, 200, "{counted:?}");
    assert!(counted.get("input_tokens").and_then(Json::as_u64).unwrap() > 128);
    let (status, refused) = server.request("POST", "/v1/responses", body.as_bytes());
    assert_eq!(status, 400, "{refused:?}");
    assert_eq!(
        refused
            .get("error")
            .and_then(|e| e.get("type"))
            .and_then(Json::as_str),
        Some("context_length_exceeded")
    );
}

fn post_wire(server: &TestServer, route: &str, body: &str) -> (String, String) {
    let timeout = Duration::from_secs(5);
    let mut socket = TcpStream::connect_timeout(&server.handle.local_addr(), timeout).unwrap();
    socket.set_read_timeout(Some(timeout)).unwrap();
    socket.set_write_timeout(Some(timeout)).unwrap();
    write!(
        socket,
        "POST {route} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    ).unwrap();
    let mut wire = String::new();
    socket.read_to_string(&mut wire).unwrap();
    let (headers, payload) = wire.split_once("\r\n\r\n").unwrap();
    (headers.to_string(), payload.to_string())
}

#[test]
fn responses_length_limited_sse_items_match_the_terminal_response() {
    let server = server();
    let body = r#"{"input":"hi","stream":true,"max_output_tokens":1,"reasoning":{"effort":"none"},"text":{"format":{"type":"json_schema","schema":{"const":"abc"}}}}"#;
    let (headers, sse) = post_wire(&server, "/v1/responses", body);
    assert!(headers.starts_with("HTTP/1.1 200"), "{headers}\n{sse}");
    let events: Vec<_> = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| json::parse(data).unwrap())
        .collect();
    assert_eq!(
        events[0].get("type").and_then(Json::as_str),
        Some("response.created")
    );
    for pair in events.windows(2) {
        let seq = |e: &Json| e.get("sequence_number").and_then(Json::as_u64).unwrap();
        assert_eq!(seq(&pair[1]), 1 + seq(&pair[0]));
    }
    let last = events.last().unwrap();
    assert_eq!(
        last.get("type").and_then(Json::as_str),
        Some("response.incomplete")
    );
    let response = last.get("response").unwrap();
    assert_eq!(
        response.get("status").and_then(Json::as_str),
        Some("incomplete")
    );
    assert_eq!(
        response.get("truncation").and_then(Json::as_str),
        Some("disabled")
    );
    assert_eq!(
        response
            .get("incomplete_details")
            .and_then(|d| d.get("reason"))
            .and_then(Json::as_str),
        Some("max_output_tokens")
    );
    assert_eq!(
        response
            .get("usage")
            .unwrap()
            .get("output_tokens")
            .and_then(Json::as_u64),
        Some(1)
    );

    let items = response.get("output").unwrap().as_array().unwrap();
    assert_eq!(items.len(), 1);
    let id = items[0].get("id").and_then(Json::as_str).unwrap();
    assert!(id.starts_with("msg_"), "{id}");
    let mut added = 0;
    let mut done = 0;
    for event in &events {
        if let Some(uid) = event.get("item_id") {
            assert_eq!(uid.as_str(), Some(id));
        }
        match event.get("type").and_then(Json::as_str) {
            Some("response.output_item.added") => {
                added += 1;
                assert_eq!(
                    event.get("item").unwrap().get("id").and_then(Json::as_str),
                    Some(id)
                );
            }
            Some("response.output_item.done") => {
                done += 1;
                assert_eq!(event.get("item"), Some(&items[0]));
            }
            _ => {}
        }
    }
    assert_eq!((added, done), (1, 1));
}

#[test]
fn ollama_refuses_invalid_limits_and_infeasible_formats_for_chat_and_generate() {
    let server = server();
    for (path, input) in [
        (
            "/api/chat",
            r#""messages":[{"role":"user","content":"hi"}]"#,
        ),
        ("/api/generate", r#""prompt":"hi""#),
    ] {
        for (fields, diagnostic) in [
            (r#""options":{"num_predict":-3}"#, "must be >= 0, -1, or -2"),
            (r#""options":{"num_predict":0.25}"#, "must be an integer"),
            (
                r#""options":{"num_predict":18446744073709551616}"#,
                "must be a non-negative integer",
            ),
            (r#""format":"xml""#, "JSON Schema object"),
            (
                r#""format":{"type":"integer","minimum":3,"maximum":2}"#,
                "unsatisfiable integer bounds",
            ),
            (r#""format":{"type":"array","maxItems":33}"#, "maxItems"),
        ] {
            let body = format!("{{{input},{fields}}}");
            let (status, reply) = server.request("POST", path, body.as_bytes());
            assert_eq!(status, 400, "{path} {body}: {reply:?}");
            let error = reply.get("error").and_then(Json::as_str).unwrap();
            assert!(
                error.contains(diagnostic),
                "expected {diagnostic:?} in {error:?}"
            );
        }
    }
}

#[test]
fn ollama_streaming_respects_top_level_switch_and_num_predict_precedence() {
    let server = server();
    for (path, input) in [
        (
            "/api/chat",
            r#""messages":[{"role":"user","content":"hi"}]"#,
        ),
        ("/api/generate", r#""prompt":"hi""#),
    ] {
        let body = format!(
            r#"{{{input},"stream":true,"think":false,"format":{{"const":"abc"}},"options":{{"stream":false,"num_predict":1,"max_tokens":0,"n_predict":0,"temperature":0}}}}"#
        );
        let (headers, ndjson) = post_wire(&server, path, &body);
        assert!(headers.starts_with("HTTP/1.1 200"), "{headers}\n{ndjson}");
        assert!(
            headers
                .to_ascii_lowercase()
                .contains("application/x-ndjson"),
            "{headers}"
        );
        let lines: Vec<_> = ndjson
            .lines()
            .map(|line| json::parse(line).unwrap())
            .collect();
        assert!(lines.len() >= 2, "{ndjson}");
        let (terminal, deltas) = lines.split_last().unwrap();
        assert!(
            deltas
                .iter()
                .all(|line| line.get("done").and_then(Json::as_bool) == Some(false))
        );
        assert_eq!(terminal.get("done").and_then(Json::as_bool), Some(true));
        assert_eq!(
            terminal.get("done_reason").and_then(Json::as_str),
            Some("length")
        );
        assert_eq!(terminal.get("eval_count").and_then(Json::as_u64), Some(1));
    }
}
