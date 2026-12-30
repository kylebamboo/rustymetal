//! Inline AVI, GIF, and APNG requests through the single-model, router, and encoder HTTP servers.

use super::audio_encoder::build_tiny_eurobert;
use super::audio_fixture::{
    b64_bytes, build_chat_omni_tokenizer, build_tiny_causal, http_req, write_tiny_vis_gguf,
};
use super::encoded_video::{FIRST, SECOND, fixture::avi};
use super::http_audio_apis::fixture::{Server, assert_error_body, config};
use crate::tmp_path::TmpPath;
use rustymetal::bert::Pooling;
use rustymetal::encoder::EncoderModel;
use rustymetal::json::{Json, parse};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, ServeConfig, serve_encoder_with_vision,
    serve_router_preloaded,
};
use rustymetal::{Device, ExecMode};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

mod apng;
#[path = "../support/apng.rs"]
mod apng_fixture;
mod gif_anim;
mod gif_fixture;

const ALIAS: &str = "tiny-video";
const VIDEO_ONLY: &str =
    "encoded video input is supported only in video_frames on embedding endpoints";
const GENERATION_ONLY_REFUSAL: &str = "server started with --embeddings (use POST /v1/embeddings)";

fn avi_uri(samples: &[&[u8]]) -> String {
    format!(
        "data:video/x-msvideo;base64,{}",
        b64_bytes(&avi(3, 2, samples, &[]))
    )
}

fn jpg_uri(sample: &[u8]) -> String {
    format!("data:image/jpeg;base64,{}", b64_bytes(sample))
}

fn causal(device: Device, projector: Option<&Path>) -> LlamaModel {
    let mut model = build_tiny_causal(device, Some(128));
    model.exec_mode = ExecMode::Exact;
    if let Some(path) = projector {
        rustymetal::vision::attach(
            &mut model,
            &build_chat_omni_tokenizer(),
            path,
            ExecMode::Exact,
            (None, None),
        )
        .unwrap();
    }
    model
}

fn serve_config(embeddings_only: bool) -> ServeConfig {
    ServeConfig {
        alias: ALIAS.into(),
        embeddings_only,
        slots: usize::from(!embeddings_only),
        max_queue_depth: 4,
        default_pooling: Some(Pooling::Last),
        ..config(128)
    }
}

fn router(model: LlamaModel, embeddings_only: bool) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        let mut cfg = ModelEntryConfig::from_serve(
            ALIAS,
            Some(PathBuf::from("/virtual/tiny-video")),
            serve_config(embeddings_only),
        );
        cfg.device = model.device;
        cfg.exec_mode = ExecMode::Exact;
        let entry = PreloadedModel {
            cfg,
            model,
            draft: None,
            tok: build_chat_omni_tokenizer(),
        };
        serve_router_preloaded(
            listener,
            RouterConfig::default(),
            vec![entry],
            Vec::new(),
            Some(tx),
        )
        .unwrap()
        .1
        .unwrap();
    });
    let shutdown = rx.recv().unwrap();
    Server(
        shutdown.local_addr(),
        Box::new(move || shutdown.shutdown()),
        Some(thread),
    )
}

fn encoder(device: Device, projector: &Path) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let worker_shutdown = Arc::clone(&shutdown);
    let tok = build_chat_omni_tokenizer();
    let store = rustymetal::vision::load_store_for_encoder(
        projector,
        device,
        ExecMode::Exact,
        (None, None),
        16,
        &tok,
    )
    .unwrap();
    let mut model = build_tiny_eurobert(device, 128);
    model.exec_mode = ExecMode::Exact;
    let thread = std::thread::spawn(move || {
        serve_encoder_with_vision(
            EncoderModel::Bert(model),
            tok,
            serve_config(true),
            Some(store),
            listener,
            worker_shutdown,
        )
        .unwrap();
    });
    Server(
        addr,
        Box::new(move || shutdown.store(true, Ordering::Release)),
        Some(thread),
    )
}

fn embedding_bits(addr: SocketAddr, path: &str, input: &str) -> Vec<u32> {
    let request = format!(r#"{{"model":"{ALIAS}","input":{input}}}"#);
    let (status, body) = http_req(addr, "POST", path, &request);
    assert_eq!(status, 200, "{path}: {body}");
    let json = parse(&body).unwrap();
    let row = if path == "/api/embed" {
        &json.get("embeddings").unwrap().as_array().unwrap()[0]
    } else {
        json.get("data").unwrap().as_array().unwrap()[0]
            .get("embedding")
            .unwrap()
    };
    let bits: Vec<_> = row
        .as_array()
        .unwrap()
        .iter()
        .map(|v| (v.as_f64().unwrap() as f32).to_bits())
        .collect();
    assert_eq!(bits.len(), 16);
    bits
}

#[test]
fn encoded_video_http_exact_cpu_metal_matches_ordered_jpegs() {
    let dir = TmpPath::dir("encoded-video-http", "parity");
    let projector = dir.join("vision.gguf");
    write_tiny_vis_gguf(&projector, 16);
    let j0 = jpg_uri(FIRST);
    let j1 = jpg_uri(SECOND);
    let inline = avi_uri(&[FIRST, SECOND]);
    let one = avi_uri(&[FIRST]);
    let devices = if cfg!(target_os = "macos") {
        &[Device::Cpu, Device::Gpu][..]
    } else {
        &[Device::Cpu]
    };
    let mut cpu_results = None;
    for &device in devices {
        let servers = [
            (
                Server::start(causal(device, Some(&projector)), serve_config(true)),
                &["/v1/embeddings", "/embeddings"][..],
            ),
            (
                router(causal(device, Some(&projector)), true),
                &["/v1/embeddings", "/embeddings"],
            ),
            (
                encoder(device, &projector),
                &["/v1/embeddings", "/embeddings", "/api/embed"],
            ),
        ];
        let mut snapshots = Vec::new();
        for (server, paths) in servers {
            for &path in paths {
                // Exercise typed fields and the alias, shorthand, string/URL-object entries,
                // and an AVI in between two still frames without changing the vision span.
                let expected = embedding_bits(
                    server.0,
                    path,
                    &format!(
                        r#"[{{"type":"text","text":"hello "}},{{"type":"video_frames","video_frames":["{j0}","{j1}"]}},{{"type":"text","text":" hello"}}]"#
                    ),
                );
                let actual = embedding_bits(
                    server.0,
                    path,
                    &format!(
                        r#"[{{"type":"text","text":"hello "}},{{"type":"video_frames","frames":[{{"url":"{inline}"}}]}},{{"type":"text","text":" hello"}}]"#
                    ),
                );
                assert_eq!(actual, expected, "{device:?} {path} ordered typed AVI");
                let standalone =
                    embedding_bits(server.0, path, &format!(r#"{{"video_frames":["{j0}"]}}"#));
                let still =
                    embedding_bits(server.0, path, &format!(r#"{{"video_frames":["{one}"]}}"#));
                assert_eq!(still, standalone, "{device:?} {path} single-frame AVI");
                let four = embedding_bits(
                    server.0,
                    path,
                    &format!(r#"{{"text":"hello ","video_frames":["{j1}","{j0}","{j1}","{j0}"]}}"#),
                );
                let mixed = embedding_bits(
                    server.0,
                    path,
                    &format!(r#"{{"text":"hello ","video_frames":["{j1}","{inline}","{j0}"]}}"#),
                );
                assert_eq!(mixed, four, "{device:?} {path} AVI expands in place");
                snapshots.extend([actual, still, mixed]);
            }
        }
        if let Some(cpu) = &cpu_results {
            assert_eq!(&snapshots, cpu, "HTTP Exact CPU and Metal bits");
        } else {
            cpu_results = Some(snapshots);
        }
    }
}

fn check_refusal(addr: SocketAddr, path: &str, request: &str, code: u16, message: &str) {
    let (status, body) = http_req(addr, "POST", path, request);
    assert_eq!(status, code, "{path}: {body}");
    let root = parse(&body).unwrap();
    let error = root.get("error").unwrap();
    if path.starts_with("/api/") {
        assert_eq!(error.as_str(), Some(message), "{path}: {body}");
    } else {
        assert_eq!(
            error.get("message").and_then(Json::as_str),
            Some(message),
            "{path}: {body}"
        );
        assert_eq!(
            error.get("type").and_then(Json::as_str),
            Some("invalid_request_error"),
            "{path}: {body}"
        );
    }
}

#[test]
fn encoded_video_http_generation_refusals_preserve_text_and_error_precedence() {
    let dir = TmpPath::dir("encoded-video-http", "refusals");
    let projector = dir.join("vision.gguf");
    write_tiny_vis_gguf(&projector, 16);
    let uri = avi_uri(&[FIRST]);
    let bare = b64_bytes(&avi(3, 2, &[FIRST], &[]));
    let chat = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"hello"}},{{"type":"video_frames","frames":["{uri}"]}}]}}]}}"#
    );
    let responses = format!(
        r#"{{"input":[{{"role":"user","content":[{{"type":"input_image","image_url":"data:image/jpeg;base64,{bare}"}}]}}]}}"#
    );
    let responses_tool_output = format!(
        r#"{{"input":[
            {{"role":"user","content":"hello"}},
            {{"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{{}}"}},
            {{"type":"function_call_output","call_id":"call_1","output":[
                {{"type":"input_image","image_url":"{uri}"}}
            ]}}
        ],"store":false}}"#
    );
    let messages = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"video/mp4","data":"{}"}}}}]}}]}}"#,
        b64_bytes(FIRST)
    );
    let anthropic_magic = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/jpeg","data":"{bare}"}}}}]}}]}}"#
    );
    let anthropic_tool_use = r#"{"messages":[
        {"role":"user","content":"hello"},
        {"role":"assistant","content":[{"type":"tool_use","id":"lookup_1","name":"lookup",
            "input":{"video_url":"https://example.test/video","video_frames":[]}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"lookup_1","content":"ok"}]}
    ]}"#;
    let ollama = format!(r#"{{"prompt":"hello","images":["{bare}"]}}"#);
    let completion = format!(r#"{{"prompt":"hello","input_video":"{uri}"}}"#);
    let ollama_embed = format!(r#"{{"input":{{"video_frames":["{uri}"]}}}}"#);
    let gif = b64_bytes(&gif_fixture::gif(3, 2, 2));
    let gif_video = format!(r#"{{"input":{{"video_frames":["data:image/gif;base64,{gif}"]}}}}"#);
    let gif_wrong_mime = format!(r#"{{"prompt":"hello","images":["data:video/gif;base64,{gif}"]}}"#);
    let png = b64_bytes(&apng_fixture::fallback_apng(2));
    let apng_chat = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/apng;base64,{png}"}}}}]}}]}}"#
    );
    let apng_messages = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"image","source":{{"type":"base64","media_type":"image/apng","data":"{png}"}}}}]}}]}}"#
    );
    let apng_wrong_mime = format!(r#"{{"prompt":"hello","images":["data:video/apng;base64,{png}","data:video/png;base64,{png}"]}}"#);
    let apng_video = format!(r#"{{"input":{{"video_frames":["data:image/apng;base64,{png}"]}}}}"#);
    let mut normal = serve_config(false);
    normal.jinja = false;
    let single = Server::start(causal(Device::Cpu, Some(&projector)), normal);
    let routed = router(causal(Device::Cpu, Some(&projector)), false);
    for addr in [single.0, routed.0] {
        for (path, body) in [
            ("/v1/chat/completions", &chat),
            ("/v1/responses", &responses),
            ("/v1/responses", &responses_tool_output),
            ("/v1/messages", &messages),
            ("/v1/messages", &anthropic_magic),
            ("/api/generate", &ollama),
            ("/v1/completions", &completion),
            ("/api/embed", &ollama_embed),
            ("/api/embed", &gif_video),
            ("/api/embeddings", &gif_video),
            ("/api/generate", &gif_wrong_mime),
            ("/v1/chat/completions", &apng_chat),
            ("/v1/messages", &apng_messages),
            ("/api/generate", &apng_wrong_mime),
            ("/api/embed", &apng_video),
        ] {
            check_refusal(addr, path, body, 400, VIDEO_ONLY);
        }
        for path in ["/v1/messages/count_tokens", "/messages/count_tokens"] {
            check_refusal(addr, path, &messages, 400, VIDEO_ONLY);
            check_refusal(addr, path, &anthropic_magic, 400, VIDEO_ONLY);
            let (status, body) = http_req(addr, "POST", path, anthropic_tool_use);
            assert_eq!(status, 200, "{path}: {body}");
        }
        for path in ["/v1/responses/input_tokens", "/responses/input_tokens"] {
            check_refusal(addr, path, &responses, 400, VIDEO_ONLY);
            check_refusal(addr, path, &responses_tool_output, 400, VIDEO_ONLY);
        }
        let (status, body) = http_req(
            addr,
            "POST",
            "/v1/completions",
            r#"{"prompt":"hello, here is a data:video/x-msvideo;base64, example","max_tokens":1}"#,
        );
        assert_eq!(status, 200, "{body}");

        let (status, body) = http_req(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"input_video":[],"#,
        );
        assert_eq!(status, 400, "{body}");
        assert!(body.contains("invalid JSON"), "{body}");
    }
    let embeddings_only = Server::start(causal(Device::Cpu, None), serve_config(true));
    let routed_embed = router(causal(Device::Cpu, None), true);
    for addr in [embeddings_only.0, routed_embed.0] {
        check_refusal(
            addr,
            "/v1/chat/completions",
            &chat,
            400,
            GENERATION_ONLY_REFUSAL,
        );
    }

    let encoder = encoder(Device::Cpu, &projector);
    check_refusal(
        encoder.0,
        "/v1/chat/completions",
        &chat,
        400,
        "loaded model is a bidirectional encoder (use POST /v1/embeddings)",
    );
    let path = "/v1/responses";
    let (status, body) = http_req(encoder.0, "POST", path, &responses);
    assert_eq!(status, 404, "{path}: {body}");
    assert_error_body(path, &body, "not_found", "unknown endpoint POST /v1/responses");
    for path in ["/v1/rerank", "/rerank"] {
        check_refusal(encoder.0, path, &completion, 400, VIDEO_ONLY);
    }
}

#[test]
fn encoded_video_http_preserves_32_mib_body_cap() {
    let server = Server::start(causal(Device::Cpu, None), serve_config(true));
    let mut stream = TcpStream::connect(server.0).unwrap();
    write!(
        stream,
        "POST /v1/embeddings HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        32 * 1024 * 1024 + 1
    ).unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (header, body) = resp.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with("HTTP/1.1 413 "), "{resp}");
    let root = parse(body).unwrap();
    assert_eq!(
        root.get("error")
            .unwrap()
            .get("message")
            .and_then(Json::as_str),
        Some("request body exceeds 32 MiB limit")
    );
}
