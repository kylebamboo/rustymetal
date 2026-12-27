#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Live wire and prefix-cache coverage for the Responses and Messages generation routes.

#[path = "http_audio_apis/fixture.rs"]
pub(crate) mod fixture;

use self::fixture::{
    MESSAGES, RESPONSES, STATELESS, Server, assert_error, assert_error_body, audio, audio_url, config, model,
    output_text, request, success,
};
use super::audio_fixture::{self, b64_bytes, build_chat_omni_tokenizer, build_tiny_causal, encode_f32_wav_16k, http_req};
use super::http_chat_audio::start_server;
use rustymetal::audio::encode_pcm16_wav_16k;
use rustymetal::json::{Json, json_quote};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::ServeConfig;
use rustymetal::vision::media::NO_AUDIO_PROJECTOR;
use rustymetal::Device;
use std::io::{Read, Write};
use std::net::TcpStream;

impl Server {
    pub(crate) fn start(model: LlamaModel, cfg: ServeConfig) -> Self {
        let (addr, shutdown, thread) = start_server(model, cfg);
        Self(addr, Box::new(move || shutdown.shutdown()), Some(thread))
    }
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

        for endpoint in [path, count_path] {
            for body_headers in ["Content-Length: 33554433\r\n\r\n", "Transfer-Encoding: chunked\r\n\r\n2000001\r\n"] {
                let mut conn = TcpStream::connect(audio_server.0).unwrap();
                write!(conn, "POST {endpoint} HTTP/1.1\r\nHost: localhost\r\n{body_headers}").unwrap();
                let mut reply = String::new();
                conn.read_to_string(&mut reply).unwrap();
                let (headers, body) = reply.split_once("\r\n\r\n").unwrap();
                assert!(headers.starts_with("HTTP/1.1 413 "), "{endpoint} {reply}");
                assert_error_body(endpoint, body, invalid, "request body exceeds 32 MiB limit");
            }
        }
    }

    let explicit_store = "audio input on /v1/responses requires explicit store:true or store:false";
    let missing_store = request(RESPONSES, &bad_b64, "").replace(STATELESS, "");
    assert_error(&audio_server, RESPONSES, &missing_store, "invalid_request_error", explicit_store);
    assert_error(&audio_server, RESPONSES, &request(RESPONSES, &bad_b64, r#","store":null"#), "invalid_request_error", explicit_store);
    for extra in [r#","store":true"#, r#","previous_response_id":null"#] {
        assert_error(&audio_server, RESPONSES, &request(RESPONSES, &bad_b64, extra), "invalid_request_error",
            "invalid argument: Invalid base64 value: invalid base64 character");
    }
    let output = format!(r#"{{"input":[{{"type":"function_call_output","call_id":"call_1","output":[{bad_b64}]}}],"store":false}}"#);
    assert_error(&audio_server, RESPONSES, &output, "invalid_request_error",
        "invalid argument: Invalid base64 value: invalid base64 character");
    let nested = format!(r#"{{"type":"tool_result","tool_use_id":"tool_1","content":[{bad_b64}]}}"#);
    assert_error(&audio_server, MESSAGES, &request(MESSAGES, &nested, ""), "invalid_request_error",
        "invalid argument: Invalid base64 value: invalid base64 character");
    let singleton = format!(r#"{{"type":"tool_result","tool_use_id":"tool_1","content":{bad_b64}}}"#);
    assert_error(&audio_server, MESSAGES, &request(MESSAGES, &singleton, ""), "invalid_request_error",
        "audio input in tool_result is not supported");
    let system = format!(r#","system":[{bad_b64}]"#);
    assert_error(&audio_server, MESSAGES, &request(MESSAGES, &normal, &system), "invalid_request_error", r#"unsupported system block type "input_audio""#);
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
