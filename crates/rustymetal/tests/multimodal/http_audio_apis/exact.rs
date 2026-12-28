//! Live routed Exact parity. Built as a library test to use the test-only sampler observer.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)] // Test code

#[path = "../audio_fixture.rs"]
pub(super) mod audio_fixture;
#[path = "fixture.rs"]
pub(super) mod fixture;
#[path = "../http_audio_s2/exact.rs"]
mod s2;

use self::audio_fixture::{b64_bytes, build_chat_omni_tokenizer, build_tiny_causal, encode_24bit_bmp, http_req};
use self::fixture::{CHAT, MESSAGES, RESPONSES, Server, assert_error, audio, audio_url, config, model, output_text, request, success};
use crate::audio::encode_pcm16_wav_16k;
use crate::json::{Json, parse};
use crate::nn::LlamaModel;
use crate::serve::media::{splice, splice_kind};
use crate::serve::{ModelEntryConfig, PreloadedModel, RouterConfig, serve_router_preloaded};
use crate::vision::media::NO_AUDIO_PROJECTOR;
use crate::{Array, Device, Result};
use std::cell::RefCell;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Sample {
    pub(super) logits: Vec<u32>,
    pub(super) token: u32,
}

thread_local! {
    // The single-slot preloaded router samples on its dedicated coordinator thread.
    static SAMPLES: RefCell<Option<mpsc::Sender<Sample>>> = const { RefCell::new(None) };
}

pub(in crate::serve) fn observe_cache_boundary(boundary: Option<usize>) {
    s2::observe_cache_boundary(boundary);
}

pub(in crate::serve) fn observe_logits(logits: &Array) -> Result<Option<Vec<u32>>> {
    SAMPLES.with(|sink| sink.borrow().is_some().then(|| logits.to_bits()).transpose())
}

pub(in crate::serve) fn observe_sample(logits: Option<Vec<u32>>, token: u32) {
    if let Some(logits) = logits {
        SAMPLES.with_borrow(|sink| {
            if let Some(tx) = sink {
                let _ = tx.send(Sample { logits, token });
            }
        });
    }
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
    let mut direct = Vec::new();
    let greedy = crate::random::SamplerChainParams { temperature: 0.0, ..Default::default() };
    let mut state = crate::random::SamplerState::new(&greedy, Default::default(), &cpu_prompt);
    for _ in 0..4 {
        let c = cpu.forward(&cpu_prompt, &mut cpu_cache, true).unwrap();
        let g = gpu.forward(&gpu_prompt, &mut gpu_cache, true).unwrap();
        let logits = c.to_bits().unwrap();
        assert_eq!(logits, g.to_bits().unwrap(), "direct mixed-media Exact step {}", direct.len());
        let token = reference::sampler::sample_token(&c.to_vec().unwrap(), &greedy, &mut state, [0; 2]).unwrap();
        direct.push(Sample { logits, token });
        if token == tok.token_to_id("<|im_end|>").unwrap() { break; }
        cpu_prompt = vec![token];
        gpu_prompt = vec![token];
    }
    assert!(direct.len() >= 2, "the fixture must exercise both prefill and decode");
    let expected = tok.decode(&direct.iter().map(|sample| sample.token).collect::<Vec<_>>(), true).unwrap();
    assert!(!expected.is_empty());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let (sample_tx, sample_rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        SAMPLES.set(Some(sample_tx));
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
    let mut chat_samples = Vec::new();
    // One prefill chunk from empty KV and one forward per greedy token, matching the direct call schedule.
    let fresh = r#","model":"audio","cache_prompt":false"#;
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
        let req = request(path, &parts(&plain), fresh);
        let response = success(&router, path, &req);
        let served = sample_rx.try_iter().collect::<Vec<_>>();
        assert_eq!(served, direct, "{path} JSON pre-sampling bits and selected token IDs vs direct Exact");
        assert_eq!(output_text(path, &response), expected, "{path} {response:?}");
        let usage = response.get("usage").unwrap();
        let input_key = if path == CHAT { "prompt_tokens" } else { "input_tokens" };
        assert_eq!(usage.get(input_key).and_then(Json::as_u64), Some(prompt_len as u64));
        if path == CHAT {
            chat_samples = served;
            continue;
        }
        assert_eq!(served, chat_samples, "{path} JSON samples vs Chat Completions");

        let mime = if path == RESPONSES { "audio/x-wav" } else { "audio/wave" };
        let mut uri = audio_url(&wav, mime);
        if path == MESSAGES {
            uri.pop();
            uri.push_str(r#","cache_control":{"type":"ephemeral"}}"#);
        }
        let sse = format!(r#"{fresh},"stream":true"#);
        let (status, body) = http_req(router.0, "POST", path, &request(path, &parts(&uri), &sse));
        assert_eq!(status, 200, "{body}");
        let served = sample_rx.try_iter().collect::<Vec<_>>();
        assert_eq!(served, direct, "{path} SSE pre-sampling bits and selected token IDs vs direct Exact");
        assert_eq!(served, chat_samples, "{path} SSE samples vs Chat Completions");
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
