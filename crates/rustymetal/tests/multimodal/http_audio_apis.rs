#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Live audio coverage for the Responses and Messages generation routes.

use crate::audio_encoder::{b64_bytes, bits, build_tiny_causal, http_req, write_audio_gguf, write_tiny_vis_gguf};
use crate::http_chat_audio::{build_chat_omni_tokenizer, default_audio_opts, encode_24bit_bmp, encode_f32_wav_16k, start_server};
use rustymetal::audio::encode_pcm16_wav_16k;
use rustymetal::json::{Json, json_quote, parse};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::media::{splice, splice_kind};
use rustymetal::serve::{ModelEntryConfig, PreloadedModel, RouterConfig, ServeConfig, serve_router_preloaded};
use rustymetal::vision::media::NO_AUDIO_PROJECTOR;
use rustymetal::{Device, ExecMode};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread::JoinHandle;

const RESPONSES: &str = "/v1/responses";
const MESSAGES: &str = "/v1/messages";
const CHAT: &str = "/v1/chat/completions";
const TEMPLATE: &str = "{% for m in messages %}{{ m.role }} {{ m.content }}{% endfor %}{% if add_generation_prompt %} assistant{% endif %}";
const STATELESS: &str = r#","store":false"#;

struct Server(SocketAddr, Box<dyn Fn()>, Option<JoinHandle<()>>);

impl Server {
    fn start(model: LlamaModel, cfg: ServeConfig) -> Self {
        let (addr, shutdown, thread) = start_server(model, cfg);
        Self(addr, Box::new(move || shutdown.shutdown()), Some(thread))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        (self.1)();
        if let Some(thread) = self.2.take() {
            let _ = thread.join();
        }
    }
}

fn model(device: Device, path: &Path, vision: bool) -> LlamaModel {
    let tok = build_chat_omni_tokenizer();
    let mut model = build_tiny_causal(device, Some(128));
    model.exec_mode = ExecMode::Exact;
    let audio_path = path.join(format!("audio-{device:?}.gguf"));
    write_audio_gguf(&audio_path, &default_audio_opts(), vec![]);
    if vision {
        let vision_path = path.join(format!("vision-{device:?}.gguf"));
        write_tiny_vis_gguf(&vision_path, 16);
        rustymetal::vision::attach(&mut model, &tok, &vision_path, ExecMode::Exact, (None, None)).unwrap();
    }
    rustymetal::audio::attach(&mut model, &tok, &audio_path, ExecMode::Exact).unwrap();
    model
}

fn config(ctx_size: usize) -> ServeConfig {
    ServeConfig { ctx_size, slots: 1, jinja: true, chat_template: Some(TEMPLATE.into()), ..ServeConfig::default() }
}

fn request(path: &str, parts: &str, extra: &str) -> String {
    let (key, max_key, store) = if path.starts_with(RESPONSES) {
        ("input", "max_output_tokens", if extra.contains("\"store\"") { "" } else { STATELESS })
    } else {
        ("messages", "max_tokens", "")
    };
    format!(r#"{{"{key}":[{{"role":"user","content":[{parts}]}}],"temperature":0,"{max_key}":4{store}{extra}}}"#)
}

fn audio(data: &str) -> String {
    format!(r#"{{"type":"input_audio","input_audio":{{"data":"{data}","format":"wav"}}}}"#)
}

fn audio_url(data: &str, mime: &str) -> String {
    format!(r#"{{"type":"audio_url","audio_url":{{"url":"data:{mime};base64,{data}"}}}}"#)
}

fn assert_error(server: &Server, path: &str, body: &str, kind: &str, message: &str) {
    let (status, body) = http_req(server.0, "POST", path, body);
    assert_eq!(status, 400, "{path} {body}");
    assert_error_body(path, &body, kind, message);
}

fn assert_error_body(path: &str, body: &str, kind: &str, message: &str) {
    let json = parse(body).unwrap();
    if path.starts_with(MESSAGES) {
        assert_eq!(json.get("type").and_then(Json::as_str), Some("error"), "{body}");
    }
    let error = json.get("error").unwrap();
    assert_eq!(error.get("type").and_then(Json::as_str), Some(kind), "{body}");
    assert_eq!(error.get("message").and_then(Json::as_str), Some(message), "{body}");
}

#[test]
fn audio_apis_wire_errors() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_apis", "wire_errors");
    let text = Server::start(build_tiny_causal(Device::Cpu, Some(128)), config(32));
    let mut cfg = config(32);
    cfg.persist.context_shift = true;
    let audio_server = Server::start(model(Device::Cpu, &dir, false), cfg);
    let small_wav = encode_pcm16_wav_16k(&[0.1; 1600]);
    let normal = audio(&b64_bytes(&small_wav));
    let mut wrong_rate = small_wav;
    wrong_rate[24..28].copy_from_slice(&8000_u32.to_le_bytes());
    let mut truncated = wrong_rate.clone();
    truncated[24..28].copy_from_slice(&16000_u32.to_le_bytes());
    truncated[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
    let bad_b64 = audio("!!!");
    let oversized_wav = "A".repeat(22_369_623); // 16,777,217 decoded bytes
    let too_many = format!("{normal},{normal},{normal},{normal},{bad_b64}");
    let duplicate_marker = format!(r#"{{"type":"text","text":"<|AUDIO|>"}},{}"#, audio("YQ=="));
    let nan_34 = audio(&b64_bytes(&encode_f32_wav_16k(21_760, f32::NAN)));
    let nan_20 = audio(&b64_bytes(&encode_f32_wav_16k(12_800, f32::NAN)));
    let overflow = format!(r#"{{"type":"text","text":"{}"}},{nan_20}"#, "hello ".repeat(20));

    for path in [RESPONSES, MESSAGES] {
        let invalid = "invalid_request_error";
        assert_error(&text, path, &request(path, &bad_b64, ""), invalid, &format!("unsupported: {NO_AUDIO_PROJECTOR}"));
        assert_error(&audio_server, path, &request(path, &too_many, ""), invalid, "invalid argument: 5 audio clips in one request (at most 4)");
        let key = if path == RESPONSES { "input" } else { "messages" };
        // An invalid first clip proves the cross-message count runs before any audio decode.
        let split = format!(
            r#"{{"{key}":[{{"role":"user","content":[{bad_b64},{normal}]}},{{"role":"assistant","content":[{normal},{normal},{normal}]}}],"store":false}}"#
        );
        assert_error(&audio_server, path, &split, invalid, "invalid argument: 5 audio clips in one request (at most 4)");

        for (parts, error) in [
            (r#"{"type":"input_audio"}"#.into(), r#"invalid argument: input_audio requires string "data""#),
            (r#"{"type":"input_audio","data":"YQ=="}"#.into(), r#"invalid argument: input_audio requires string "format""#),
            (r#"{"type":"audio_url"}"#.into(), r#"invalid argument: audio_url part requires "audio_url" string or {"url": ...}"#),
            (r#"{"type":"input_audio","data":"YQ==","format":"mp3"}"#.into(), r#"unsupported: unsupported input_audio format "mp3" (supported: "wav")"#),
            (r#"{"type":"audio_url","url":"HTTPS://example.invalid/clip.wav"}"#.into(), "unsupported: remote audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)"),
            (r#"{"type":"audio_url","audio_url":"FILE:///tmp/clip.wav"}"#.into(), "unsupported: file:// audio URLs are not supported: send audio as a data: URI (data:audio/wav;base64,...)"),
            (audio(&oversized_wav), "invalid argument: audio: input size 16777217 bytes exceeds limit (16777216 bytes)"),
            (bad_b64.clone(), "invalid argument: Invalid base64 value: invalid base64 character"),
            (audio(&b64_bytes(b"not-wav-data")), "malformed input: wav: missing RIFF/WAVE header"),
            (audio(&b64_bytes(&truncated)), "malformed input: wav: truncated chunk"),
            (audio(&b64_bytes(&wrong_rate)), "invalid argument: audio: sample rate 8000 Hz is not 16000 Hz (resampling is not supported)"),
            (duplicate_marker.clone(), "the prompt holds 2 audio placeholder tokens for 1 audio clips (is the placeholder text in the message?)"),
            (nan_34.clone(), "the request's audio clips need more than 32 tokens (the context size)"),
        ] {
            assert_error(&audio_server, path, &request(path, &parts, r#","stream":true"#), invalid, error);
        }
        assert_error(&audio_server, path, &request(path, &overflow, ""), "context_length_exceeded", "prompt with audio (44 tokens) exceeds server ctx_size (32)");

        let count_path = if path == RESPONSES { "/v1/responses/input_tokens" } else { "/v1/messages/count_tokens" };
        assert_error(&text, count_path, &request(count_path, &bad_b64, ""), invalid, "audio input is not supported on token-count endpoints");
        assert_error(&audio_server, count_path, &request(count_path, &bad_b64, ""), invalid, "audio input is not supported on token-count endpoints");

        for body_headers in ["Content-Length: 33554433\r\n\r\n", "Transfer-Encoding: chunked\r\n\r\n2000001\r\n"] {
            let mut conn = TcpStream::connect(audio_server.0).unwrap();
            write!(conn, "POST {path} HTTP/1.1\r\nHost: localhost\r\n{body_headers}").unwrap();
            let mut reply = String::new();
            conn.read_to_string(&mut reply).unwrap();
            let (headers, body) = reply.split_once("\r\n\r\n").unwrap();
            assert!(headers.starts_with("HTTP/1.1 413 "), "{reply}");
            assert_error_body(path, body, invalid, "request body exceeds 32 MiB limit");
        }
    }

    let stateless_guard = "audio input on /v1/responses requires store:false and no previous_response_id";
    let missing_store = request(RESPONSES, &bad_b64, "").replace(STATELESS, "");
    assert_error(&audio_server, RESPONSES, &missing_store, "invalid_request_error", stateless_guard);
    for extra in [r#","store":true"#, r#","store":null"#, r#","previous_response_id":"missing""#, r#","previous_response_id":null"#] {
        assert_error(&audio_server, RESPONSES, &request(RESPONSES, &bad_b64, extra), "invalid_request_error", stateless_guard);
    }
    let output = format!(r#"{{"input":[{{"type":"function_call_output","call_id":"call_1","output":[{bad_b64}]}}]}}"#);
    assert_error(&audio_server, RESPONSES, &output, "invalid_request_error", "audio input in function_call_output is not supported");
    let nested = format!(r#"{{"type":"tool_result","tool_use_id":"tool_1","content":[{bad_b64}]}}"#);
    assert_error(&audio_server, MESSAGES, &request(MESSAGES, &nested, ""), "invalid_request_error", "audio input in tool_result is not supported");
    let system = format!(r#","system":[{bad_b64}]"#);
    assert_error(&audio_server, MESSAGES, &request(MESSAGES, &normal, &system), "invalid_request_error", r#"unsupported system block type "input_audio""#);
}

fn success(server: &Server, path: &str, request: &str) -> Json {
    let (status, body) = http_req(server.0, "POST", path, request);
    assert_eq!(status, 200, "{path} {body}");
    parse(&body).unwrap()
}

fn output_text(path: &str, response: &Json) -> String {
    if path == CHAT {
        return response.get("choices").and_then(Json::as_array).unwrap()[0]
            .get("message").and_then(|m| m.get("content")).and_then(Json::as_str).unwrap().into();
    }
    let items = if path == RESPONSES {
        response.get("output").and_then(Json::as_array).unwrap().iter()
            .filter_map(|m| m.get("content").and_then(Json::as_array)).flatten().collect::<Vec<_>>()
    } else {
        response.get("content").and_then(Json::as_array).unwrap().iter().collect()
    };
    items.into_iter().filter_map(|item| item.get("text").and_then(Json::as_str)).collect()
}

fn mixed_prompt(model: &LlamaModel, bmp: &[u8], wav: &[u8]) -> Vec<u32> {
    let tok = build_chat_omni_tokenizer();
    let store = model.media.as_ref().unwrap();
    let vision = store.config().unwrap().kind;
    let marker = vision.prompt_marker();
    let aud_marker = store.audio_prompt_marker().unwrap();
    let mut tokens = tok.encode(&format!("user hello{marker}listen{aud_marker}world assistant"), false).unwrap();
    let (mut image, img_ids) = store.prepare(bmp).unwrap();
    let (mut audio, aud_ids) = store.prepare_audio(wav).unwrap();
    store.ensure(&mut image).unwrap();
    store.ensure_audio(&mut audio).unwrap();
    splice(&mut tokens, tok.token_to_id(vision.marker_parts().1).unwrap(), &[img_ids], &mut []).unwrap();
    splice_kind(&mut tokens, store.audio_marker_ids().unwrap().1, &[aud_ids], &mut [], "audio", "audio clips").unwrap();
    tokens
}

#[test]
fn audio_apis_exact_order_and_router() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_apis", "exact");
    let cpu = model(Device::Cpu, &dir, true);
    let gpu = model(Device::Gpu, &dir, true);
    let bmp = encode_24bit_bmp(16, 16);
    let wav = encode_pcm16_wav_16k(&[0.25; 1600]);
    let mut cpu_prompt = mixed_prompt(&cpu, &bmp, &wav);
    let mut gpu_prompt = mixed_prompt(&gpu, &bmp, &wav);
    let prompt_len = cpu_prompt.len();
    let tok = build_chat_omni_tokenizer();
    let mut cpu_cache = cpu.new_cache();
    let mut gpu_cache = gpu.new_cache();
    let mut generated = Vec::new();
    for _ in 0..4 {
        let c = cpu.forward(&cpu_prompt, &mut cpu_cache, true).unwrap().to_vec().unwrap();
        let g = gpu.forward(&gpu_prompt, &mut gpu_cache, true).unwrap().to_vec().unwrap();
        assert_eq!(bits(&c), bits(&g), "direct mixed-media Exact parity");
        let token = c.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        generated.push(token);
        if token == tok.token_to_id("<|im_end|>").unwrap() { break; }
        cpu_prompt = vec![token];
        gpu_prompt = vec![token];
    }
    let expected = tok.decode(&generated, true).unwrap();
    assert!(!expected.is_empty());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        let entries = [
            ("audio", gpu),
            ("text", build_tiny_causal(Device::Cpu, Some(128))),
        ].into_iter().map(|(alias, model)| PreloadedModel {
            cfg: ModelEntryConfig::from_serve(alias, Some(PathBuf::from(format!("/virtual/{alias}"))), config(128)),
            model, draft: None, tok: build_chat_omni_tokenizer(),
        }).collect();
        let (_, result) = serve_router_preloaded(listener, RouterConfig::default(), entries, Vec::new(), Some(tx)).unwrap();
        result.unwrap();
    });
    let shutdown = rx.recv().unwrap();
    let router = Server(shutdown.local_addr(), Box::new(move || shutdown.shutdown()), Some(thread));

    let bmp = b64_bytes(&bmp);
    let wav = b64_bytes(&wav);
    for path in [CHAT, RESPONSES, MESSAGES] {
        let image = if path == MESSAGES {
            format!(r#"{{"type":"image","source":{{"type":"base64","data":"{bmp}"}}}}"#)
        } else {
            format!(r#"{{"type":"input_image","image_url":"data:image/bmp;base64,{bmp}"}}"#)
        };
        let plain = audio(&wav);
        let parts = |clip: &str| format!(
            r#"{{"type":"text","text":"hello"}},{image},{{"type":"text","text":"listen"}},{clip},{{"type":"text","text":"world"}}"#
        );
        let req = request(path, &parts(&plain), r#","model":"audio""#);
        let response = success(&router, path, &req);
        assert_eq!(output_text(path, &response), expected, "{path} {response:?}");
        let usage = response.get("usage").unwrap();
        let input_key = if path == CHAT { "prompt_tokens" } else { "input_tokens" };
        assert_eq!(usage.get(input_key).and_then(Json::as_u64), Some(prompt_len as u64));
        if path == CHAT { continue; }

        let mime = if path == RESPONSES { "audio/x-wav" } else { "audio/wave" };
        let mut uri = audio_url(&wav, mime);
        if path == MESSAGES {
            uri.pop();
            uri.push_str(r#","cache_control":{"type":"ephemeral"}}"#);
        }
        let (status, body) = http_req(router.0, "POST", path, &request(path, &parts(&uri), r#","model":"audio","stream":true"#));
        assert_eq!(status, 200, "{body}");
        let mut streamed = String::new();
        let mut stopped = false;
        for data in body.lines().filter_map(|line| line.strip_prefix("data: ")) {
            let event = parse(data).unwrap();
            match event.get("type").and_then(Json::as_str) {
                Some("response.output_text.delta") => streamed.push_str(event.get("delta").and_then(Json::as_str).unwrap()),
                Some("content_block_delta") => {
                    streamed.push_str(event.get("delta").and_then(|d| d.get("text")).and_then(Json::as_str).unwrap_or(""));
                }
                Some("response.completed" | "response.incomplete" | "message_stop") => stopped = true,
                _ => {}
            }
        }
        assert!(stopped, "{body}");
        assert_eq!(streamed, expected, "{path} {body}");
        let bad = request(path, &audio("!!!"), r#","model":"text""#);
        assert_error(&router, path, &bad, "invalid_request_error", &format!("unsupported: {NO_AUDIO_PROJECTOR}"));
    }
}

#[test]
fn audio_apis_prefix_isolation_and_stateless_store() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_apis", "prefix");
    let cpu = model(Device::Cpu, &dir, false);
    let tok = build_chat_omni_tokenizer();
    let store = cpu.media.as_ref().unwrap();
    let marker = store.audio_prompt_marker().unwrap();
    let first_audio = tok.encode(&format!("user {marker}hello assistant"), false).unwrap()
        .iter().position(|&id| id == store.audio_marker_ids().unwrap().1).unwrap() as u64;
    let save_dir = dir.join("slots");
    std::fs::create_dir_all(&save_dir).unwrap();
    let mut cfg = config(128);
    cfg.persist.slot_save_path = Some(save_dir);
    let server = Server::start(cpu, cfg);
    let wav_a = b64_bytes(&encode_pcm16_wav_16k(&[0.1; 1600]));
    let wav_b = b64_bytes(&encode_pcm16_wav_16k(&[0.2; 1600]));
    let msg = |clip: &str| format!(r#"{clip},{{"type":"text","text":"hello"}}"#);
    let get = |path, clip: &str| success(&server, path, &request(path, &msg(clip), ""));
    let resp = get(RESPONSES, &audio(&wav_a));
    let id = resp.get("id").and_then(Json::as_str).unwrap();
    let follow = format!(r#"{{"previous_response_id":{},"input":"hello","store":false}}"#, json_quote(id));
    let (status, body) = http_req(server.0, "POST", RESPONSES, &follow);
    assert_eq!(status, 404, "stateless response {id} entered history: {body}");
    let prompt = resp.get("usage").and_then(|u| u.get("input_tokens")).and_then(Json::as_u64).unwrap();
    let same = get(MESSAGES, &audio_url(&wav_a, "audio/wav"));
    let reused = same.get("usage").and_then(|u| u.get("cache_read_input_tokens")).and_then(Json::as_u64).unwrap();
    assert!(reused >= prompt - 1, "the same WAV should reuse all eligible audio rows: {same:?}");
    assert_eq!(output_text(MESSAGES, &same), output_text(RESPONSES, &resp));
    let distinct = get(MESSAGES, &audio(&wav_b));
    let reused = distinct.get("usage").and_then(|u| u.get("cache_read_input_tokens")).and_then(Json::as_u64).unwrap();
    assert_eq!(reused, first_audio, "different WAV must diverge at the first audio row");
    let (status, body) = http_req(server.0, "POST", "/slots/0?action=save", r#"{"filename":"audio.bin"}"#);
    assert_eq!(status, 400, "slot-save accepted media KV: {body}");
}
