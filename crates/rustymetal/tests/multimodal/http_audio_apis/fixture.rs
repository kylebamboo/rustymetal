#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)] // Test fixture

use super::audio_fixture::{
    build_chat_omni_tokenizer, build_tiny_causal, default_audio_opts, http_req, write_audio_gguf, write_tiny_vis_gguf,
};
use rustymetal::json::{Json, parse};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::ServeConfig;
use rustymetal::{Device, ExecMode};
use std::net::SocketAddr;
use std::path::Path;
use std::thread::JoinHandle;

pub(crate) const RESPONSES: &str = "/v1/responses";
pub(crate) const MESSAGES: &str = "/v1/messages";
pub(crate) const CHAT: &str = "/v1/chat/completions";
const TEMPLATE: &str = "{% for m in messages %}{{ m.role }} {{ m.content }}{% endfor %}{% if add_generation_prompt %} assistant{% endif %}";
pub(crate) const STATELESS: &str = r#","store":false"#;

pub(crate) struct Server(pub(crate) SocketAddr, pub(crate) Box<dyn Fn()>, pub(crate) Option<JoinHandle<()>>);

impl Drop for Server {
    fn drop(&mut self) {
        (self.1)();
        if let Some(thread) = self.2.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) fn model(device: Device, path: &Path, vision: bool) -> LlamaModel {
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

pub(crate) fn config(ctx_size: usize) -> ServeConfig {
    ServeConfig { ctx_size, slots: 1, jinja: true, chat_template: Some(TEMPLATE.into()), ..ServeConfig::default() }
}

pub(crate) fn request(path: &str, parts: &str, extra: &str) -> String {
    let (key, max_key, store) = if path.starts_with(RESPONSES) {
        ("input", "max_output_tokens", if extra.contains("\"store\"") { "" } else { STATELESS })
    } else {
        ("messages", "max_tokens", "")
    };
    format!(r#"{{"{key}":[{{"role":"user","content":[{parts}]}}],"temperature":0,"{max_key}":4{store}{extra}}}"#)
}

pub(crate) fn audio(data: &str) -> String {
    format!(r#"{{"type":"input_audio","input_audio":{{"data":"{data}","format":"wav"}}}}"#)
}

pub(crate) fn audio_url(data: &str, mime: &str) -> String {
    format!(r#"{{"type":"audio_url","audio_url":{{"url":"data:{mime};base64,{data}"}}}}"#)
}

pub(crate) fn assert_error(server: &Server, path: &str, body: &str, kind: &str, message: &str) {
    let (status, body) = http_req(server.0, "POST", path, body);
    assert_eq!(status, 400, "{path} {body}");
    assert_error_body(path, &body, kind, message);
}

pub(crate) fn assert_error_body(path: &str, body: &str, kind: &str, message: &str) {
    let json = parse(body).unwrap();
    if path.starts_with(MESSAGES) {
        assert_eq!(json.get("type").and_then(Json::as_str), Some("error"), "{body}");
    }
    let error = json.get("error").unwrap();
    assert_eq!(error.get("type").and_then(Json::as_str), Some(kind), "{body}");
    assert_eq!(error.get("message").and_then(Json::as_str), Some(message), "{body}");
}

pub(crate) fn success(server: &Server, path: &str, request: &str) -> Json {
    let (status, body) = http_req(server.0, "POST", path, request);
    assert_eq!(status, 200, "{path} {body}");
    parse(&body).unwrap()
}

pub(crate) fn output_text(path: &str, response: &Json) -> String {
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
