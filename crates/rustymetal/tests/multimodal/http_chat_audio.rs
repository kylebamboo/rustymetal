#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `/v1/chat/completions` audio input (`input_audio` & `audio_url`) tests:
//! - `chat_audio_parsing`: `input_audio`, `audio_url`, mixed parts, `flatten_media_with_audio`
//!   (`--jinja` == `--no-jinja`), `cache_control`, `splice_kind`, and pinned schema/URL strings.
//! - `chat_audio_refusals`: text-only & vision-only `400 NO_AUDIO_PROJECTOR` (pre-base64),
//!   5 clips (`> 4` before clip 5), bad format/URL, placeholder mismatch (pre-header/PCM),
//!   `> ctx_size` pre-decode with NaN IEEE-F32 PCM (per-modality, combined, `--context-shift`,
//!   mixed image+audio), and deferred `/v1/responses` & `/api/chat` `400 NO_AUDIO_PROJECTOR`.
//! - `chat_audio_exact_parity`: live `serve_with_listener` & multi-model router (`qwen2.5o` +
//!   `qwen3vl_merger`), `input_audio` == `audio_url` == direct Exact GPU == CPU `0-ULP`, SSE,
//!   mixed image+audio, turn-2 `cached_tokens` reuse vs divergence, and `slot_save` refusal.

use crate::audio_encoder::{
    AudioFixtureOpts, b64_bytes, bits, build_tiny_causal, http_req, write_audio_gguf, write_tiny_vis_gguf,
};
use rustymetal::audio::encode_pcm16_wav_16k;
use rustymetal::gguf::GgmlType;
use rustymetal::json::{Json, parse};
use rustymetal::serve::chat::{
    AudioParts, MediaParts, parse_messages, parse_messages_media, parse_messages_multimodal,
};
use rustymetal::serve::media::{flatten_media_with_audio, splice_kind};
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, ServeConfig, ShutdownHandle, serve_router_preloaded, serve_with_listener,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::vision::media::{AUDIO_BIT, MEDIA_BIT, NO_AUDIO_PROJECTOR, start_id};
use rustymetal::{Device, ExecMode};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;

const CHAT_OMNI_TOK_JSON: &str = r###"{
  "version": "1.0",
  "added_tokens": [
    { "id": 10, "content": "<|vision_start|>", "special": true },
    { "id": 11, "content": "<|image_pad|>", "special": true },
    { "id": 12, "content": "<|vision_end|>", "special": true },
    { "id": 13, "content": "<|audio_bos|>", "special": true },
    { "id": 14, "content": "<|AUDIO|>", "special": true },
    { "id": 15, "content": "<|audio_eos|>", "special": true },
    { "id": 30, "content": "<|im_start|>", "special": true },
    { "id": 31, "content": "<|im_end|>", "special": true }
  ],
  "normalizer": { "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": true, "lowercase": true },
  "pre_tokenizer": { "type": "BertPreTokenizer" },
  "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true },
  "model": {
    "type": "WordPiece",
    "unk_token": "[UNK]",
    "continuing_subword_prefix": "##",
    "max_input_chars_per_word": 100,
    "vocab": {
      "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
      "hello": 4, "audio": 5, "world": 6, "user": 7, "assistant": 8, "system": 9,
      "<|vision_start|>": 10, "<|image_pad|>": 11, "<|vision_end|>": 12,
      "<|audio_bos|>": 13, "<|AUDIO|>": 14, "<|audio_eos|>": 15,
      "listen": 16, "describe": 17, "more": 18, "next": 19, "yes": 20, "no": 21,
      "alpha": 22, "beta": 23, "gamma": 24, "delta": 25, "one": 26, "two": 27, "three": 28, "four": 29,
      "<|im_start|>": 30, "<|im_end|>": 31
    }
  }
}"###;

fn build_chat_omni_tokenizer() -> Tokenizer {
    Tokenizer::from_json(&parse(CHAT_OMNI_TOK_JSON).unwrap()).unwrap()
}

fn encode_24bit_bmp(w: u32, h: u32) -> Vec<u8> {
    let row_bytes = (w * 3) as usize;
    let pad = (4 - (row_bytes % 4)) % 4;
    let file_size = 54 + (row_bytes + pad) * h as usize;
    let mut b = Vec::with_capacity(file_size);
    b.extend_from_slice(b"BM");
    b.extend_from_slice(&(file_size as u32).to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&54u32.to_le_bytes());
    b.extend_from_slice(&40u32.to_le_bytes());
    b.extend_from_slice(&(w as i32).to_le_bytes());
    b.extend_from_slice(&(h as i32).to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&24u16.to_le_bytes());
    b.extend_from_slice(&[0u8; 24]);
    for y in 0..h {
        for x in 0..w {
            b.extend_from_slice(&[((x * 17) & 255) as u8, ((y * 23) & 255) as u8, 120]);
        }
        b.resize(b.len() + pad, 0);
    }
    b
}

/// Valid RIFF/WAVE header whose IEEE F32 samples are `sample` (e.g. `f32::NAN`):
/// `plan_wav` succeeds with 0 PCM allocation; `decode_wav_mono_16k` rejects sample 0 as non-finite.
fn encode_f32_wav_16k(n_samples: usize, sample: f32) -> Vec<u8> {
    let data_bytes = n_samples * 4;
    let riff_size = 36u32.saturating_add(data_bytes as u32);
    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float 32-bit
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&16_000u32.to_le_bytes());
    out.extend_from_slice(&(16_000u32 * 4).to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for _ in 0..n_samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

fn default_audio_opts() -> AudioFixtureOpts {
    AudioFixtureOpts {
        n_embd: 16,
        n_head: 2,
        n_ff: 32,
        proj_dim: 16,
        n_window: 100,
        stack_factor: 2,
        conv_ty: GgmlType::F32,
        lin_ty: GgmlType::F32,
        with_pos_embd: false,
        with_k_bias: false,
        mlp_proj: true,
        use_gelu_erf: true,
    }
}

#[test]
fn chat_audio_parsing() {
    let b1 = b"wav1";
    let b2 = b"wav2";
    let b3 = b"wav3";
    let b4 = b"wav4";
    let img = b"img1";
    let root = parse(&format!(
        r#"{{"model":"m","messages":[{{"role":"user","content":[
            {{"type":"text","text":"first"}},
            {{"type":"image_url","image_url":{{"url":"data:image/png;base64,{}"}}}},
            {{"type":"text","text":"mid"}},
            {{"type":"input_audio","input_audio":{{"data":"{}","format":"WAV"}},"cache_control":{{"type":"ephemeral"}}}},
            {{"type":"text","text":"after"}},
            {{"type":"text","text":"next"}},
            {{"type":"audio_url","audio_url":"data:audio/x-wav;base64,{}"}},
            {{"type":"audio_url","audio_url":{{"url":"data:audio/wave;base64,{}"}}}},
            {{"type":"input_audio","data":"data:audio/wav;base64,{}","format":"wav"}}
        ]}}]}}"#,
        b64_bytes(img),
        b64_bytes(b1),
        b64_bytes(b2),
        b64_bytes(b3),
        b64_bytes(b4),
    ))
    .unwrap();

    let mut media = MediaParts { marker: "<IMG>".into(), files: Vec::new() };
    let mut audio = AudioParts { marker: "<AUD>".into(), files: Vec::new() };
    let msgs = parse_messages_multimodal(&root, Some(&mut media), Some(&mut audio)).unwrap();
    let want_content = "first<IMG>mid<AUD>after\nnext<AUD><AUD><AUD>";
    assert_eq!(msgs[0].content, want_content);
    assert_eq!(msgs[0].cache_prefix_bytes, Some("first<IMG>mid<AUD>".len()));
    assert_eq!(media.files, vec![img.to_vec()]);
    assert_eq!(audio.files, vec![b1.to_vec(), b2.to_vec(), b3.to_vec(), b4.to_vec()]);

    // `--jinja` (`flatten_media_with_audio`) == `--no-jinja` (`parse_messages_multimodal`).
    let flat = flatten_media_with_audio(&root, Some("<IMG>"), Some("<AUD>"));
    let flat_content = flat.get("messages").unwrap().as_array().unwrap()[0]
        .get("content")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(flat_content, want_content);

    // `parse_messages` (text-only) and `parse_messages_media` (vision-only) refuse audio with `NO_AUDIO_PROJECTOR`.
    let aud_only_root = parse(&format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{}","format":"wav"}}}}]}}]}}"#,
        b64_bytes(b1),
    ))
    .unwrap();
    assert_eq!(parse_messages(&aud_only_root).unwrap_err().to_string(), format!("unsupported: {NO_AUDIO_PROJECTOR}"));
    let mut img_only = MediaParts { marker: "<IMG>".into(), files: Vec::new() };
    assert_eq!(
        parse_messages_media(&root, Some(&mut img_only)).unwrap_err().to_string(),
        format!("unsupported: {NO_AUDIO_PROJECTOR}")
    );

    // `reasoning_content` still refuses audio parts even when an audio projector is present.
    let rc_root = parse(&format!(
        r#"{{"messages":[{{"role":"assistant","content":"ok","reasoning_content":[{{"type":"input_audio","input_audio":{{"data":"{}","format":"wav"}}}}]}}]}}"#,
        b64_bytes(b1),
    ))
    .unwrap();
    let mut a_rc = AudioParts { marker: "<AUD>".into(), files: Vec::new() };
    assert!(parse_messages_multimodal(&rc_root, None, Some(&mut a_rc)).unwrap_err().to_string().contains(NO_AUDIO_PROJECTOR));

    // Pinned schema / URL error strings verbatim.
    let bad_cases: &[(&str, &str)] = &[
        (
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":"bad"}]}]}"#,
            "input_audio must be an object {\"data\": \"<base64>\", \"format\": \"wav\"}",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]}"#,
            "input_audio requires string \"data\"",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"aGk="}}]}]}"#,
            "input_audio requires string \"format\"",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"  ","format":"wav"}}]}]}"#,
            "input_audio \"data\" must not be empty",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"aGk=","format":"mp3"}}]}]}"#,
            "unsupported input_audio format \"mp3\" (supported: \"wav\")",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":123}]}]}"#,
            "audio_url part requires \"audio_url\" string or {\"url\": ...}",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"https://example.com/a.wav"}]}]}"#,
            "remote audio URLs are not supported:",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"file:///tmp/a.wav"}}]}]}"#,
            "file:// audio URLs are not supported:",
        ),
        (
            r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"data:audio/mpeg;base64,aGk="}]}]}"#,
            "unsupported audio URI format: data:audio/mpeg;base64 (expected data:audio/wav;base64,...)",
        ),
    ];
    for &(body, want) in bad_cases {
        let j = parse(body).unwrap();
        let mut a = AudioParts { marker: "<AUD>".into(), files: Vec::new() };
        let err = parse_messages_multimodal(&j, None, Some(&mut a)).unwrap_err().to_string();
        assert!(err.contains(want), "body={body}: expected {want:?}, got {err:?}");
    }

    // `splice_kind` expands audio placeholders and shifts prefix boundaries.
    let mut toks = vec![1, 14, 2, 14, 3];
    let (mut sys, mut cc) = (2usize, 4usize);
    let ids = [
        vec![start_id(AUDIO_BIT), MEDIA_BIT | AUDIO_BIT | 1, MEDIA_BIT | AUDIO_BIT | 2],
        vec![start_id(AUDIO_BIT | 1), MEDIA_BIT | AUDIO_BIT | 1],
    ];
    splice_kind(&mut toks, 14, &ids, &mut [&mut sys, &mut cc], "audio", "audio clips").unwrap();
    assert_eq!(toks, vec![1, ids[0][0], ids[0][1], ids[0][2], 2, ids[1][0], ids[1][1], 3]);
    assert_eq!((sys, cc), (4, 7));
}

fn start_server(model: rustymetal::nn::LlamaModel, mut cfg: ServeConfig) -> (std::net::SocketAddr, ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    cfg.host = "127.0.0.1".into();
    cfg.port = 0;
    let tok = build_chat_omni_tokenizer();
    let handle = std::thread::spawn(move || {
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let sh = rx.recv().unwrap();
    let addr = sh.local_addr();
    (addr, sh, handle)
}

#[test]
fn chat_audio_refusals() {
    let dir = crate::tmp_path::TmpPath::dir("http_chat_audio", "refusals");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    let aud_path = dir.join("aud.gguf");
    write_tiny_vis_gguf(&vis_path, 16);
    write_audio_gguf(&aud_path, &default_audio_opts(), vec![]);
    let tok = build_chat_omni_tokenizer();

    let wav_ok = encode_pcm16_wav_16k(&vec![0.1f32; 1600]); // 2 audio tokens
    let wav_ok_b64 = b64_bytes(&wav_ok);
    let bmp_b64 = b64_bytes(&encode_24bit_bmp(16, 16));

    // 1. Text-only & vision-only servers return 400 NO_AUDIO_PROJECTOR BEFORE base64 decode.
    let m_text = build_tiny_causal(Device::Cpu, Some(64));
    let (addr_t, sh_t, h_t) = start_server(m_text, ServeConfig { ctx_size: 64, slots: 1, alias: "text".into(), ..ServeConfig::default() });
    let mut m_vis = build_tiny_causal(Device::Cpu, Some(64));
    rustymetal::vision::attach(&mut m_vis, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let (addr_v, sh_v, h_v) = start_server(m_vis, ServeConfig { ctx_size: 64, slots: 1, alias: "vis".into(), ..ServeConfig::default() });

    for (label, addr) in [("text-only", addr_t), ("vision-only", addr_v)] {
        for req in [
            r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"!!!not-base64!!!","format":"wav"}}]}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"https://example.com/a.wav"}]}]}"#,
        ] {
            let (code, body) = http_req(addr, "POST", "/v1/chat/completions", req);
            assert_eq!(code, 400, "{label}: {body}");
            assert!(body.contains(NO_AUDIO_PROJECTOR), "{label}: {body}");
        }
    }
    sh_t.shutdown();
    h_t.join().unwrap();
    sh_v.shutdown();
    h_v.join().unwrap();

    // 2. Audio + vision server (ctx_size = 32, plain and with `--context-shift`).
    let mut m_dual = build_tiny_causal(Device::Cpu, Some(64));
    rustymetal::vision::attach(&mut m_dual, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    rustymetal::audio::attach(&mut m_dual, &tok, &aud_path, ExecMode::Exact).unwrap();
    let (addr, sh, h) = start_server(m_dual, ServeConfig { ctx_size: 32, slots: 1, alias: "dual".into(), ..ServeConfig::default() });

    // > 4 clips: clip 5 has invalid base64 so refusal proves pre-decode before clip 5.
    let five_clips = format!(
        r#"{{"messages":[{{"role":"user","content":[
            {{"type":"input_audio","input_audio":{{"data":"{wav_ok_b64}","format":"wav"}}}},
            {{"type":"input_audio","input_audio":{{"data":"{wav_ok_b64}","format":"wav"}}}},
            {{"type":"input_audio","input_audio":{{"data":"{wav_ok_b64}","format":"wav"}}}},
            {{"type":"input_audio","input_audio":{{"data":"{wav_ok_b64}","format":"wav"}}}},
            {{"type":"input_audio","input_audio":{{"data":"!!!bad-clip-5!!!","format":"wav"}}}}
        ]}}]}}"#
    );
    let (code, body) = http_req(addr, "POST", "/v1/chat/completions", &five_clips);
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("5 audio clips in one request (at most 4)"), "{body}");

    // Bad format & remote/file URL.
    for (req, want) in [
        (r#"{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"aGk=","format":"ogg"}}]}]}"#, "unsupported input_audio format \"ogg\" (supported: \"wav\")"),
        (r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"https://example.com/x.wav"}]}]}"#, "remote audio URLs are not supported:"),
        (r#"{"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"file:///tmp/x.wav"}]}]}"#, "file:// audio URLs are not supported:"),
    ] {
        let (code, body) = http_req(addr, "POST", "/v1/chat/completions", req);
        assert_eq!(code, 400, "{body}");
        let msg = parse(&body).unwrap().get("error").unwrap().get("message").unwrap().as_str().unwrap().to_string();
        assert!(msg.contains(want), "expected {want:?} in {msg:?}");
    }

    // Placeholder mismatch strictly BEFORE WAV header/PCM decode (truncated WAV bytes).
    let trunc_b64 = b64_bytes(b"RIFF\x04\x00\x00\x00WAVE");
    let ph_req = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"<|AUDIO|>"}},{{"type":"input_audio","input_audio":{{"data":"{trunc_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body) = http_req(addr, "POST", "/v1/chat/completions", &ph_req);
    assert_eq!(code, 400, "{body}");
    assert!(
        body.contains("the prompt holds 2 audio placeholder tokens for 1 audio clips (is the placeholder text in the message?)"),
        "{body}"
    );

    // Per-modality > ctx_size (32): 34 tokens planned from header, PCM filled with NaN (proves 0 PCM decode).
    // 34 tokens * 4 * 160 = 21_760 samples -> 136 mel -> 68 conv2 -> 34 tokens (> 32).
    let nan_34_b64 = b64_bytes(&encode_f32_wav_16k(21_760, f32::NAN));
    let per_mod_req = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{nan_34_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body) = http_req(addr, "POST", "/v1/chat/completions", &per_mod_req);
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("invalid_request_error"), "{body}");
    assert!(body.contains("the request's audio clips need more than 32 tokens (the context size)"), "{body}");
    assert!(!body.contains("non-finite"), "decoded PCM before ctx check: {body}");

    // Combined > ctx_size (32) with NaN PCM: 20 audio tokens (12_800 samples) + 20 text tokens -> >= 32, pre-PCM.
    let nan_20_b64 = b64_bytes(&encode_f32_wav_16k(12_800, f32::NAN));
    let long_txt = "hello ".repeat(20);
    let comb_req = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"{long_txt}"}},{{"type":"input_audio","input_audio":{{"data":"{nan_20_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body) = http_req(addr, "POST", "/v1/chat/completions", &comb_req);
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("context_length_exceeded"), "{body}");
    assert!(body.contains("prompt with audio (") && body.contains("exceeds server ctx_size (32)"), "{body}");
    assert!(!body.contains("non-finite"), "decoded PCM before combined ctx check: {body}");

    // Deferred `/v1/responses` & `/api/chat` refuse audio with `400 NO_AUDIO_PROJECTOR`.
    let resp_req = format!(
        r#"{{"input":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_ok_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body) = http_req(addr, "POST", "/v1/responses", &resp_req);
    assert_eq!(code, 400, "/v1/responses: {body}");
    assert!(body.contains(NO_AUDIO_PROJECTOR), "/v1/responses: {body}");
    let ollama_req = format!(
        r#"{{"model":"dual","stream":false,"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_ok_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body) = http_req(addr, "POST", "/api/chat", &ollama_req);
    assert_eq!(code, 400, "/api/chat: {body}");
    assert!(body.contains(NO_AUDIO_PROJECTOR), "/api/chat: {body}");

    sh.shutdown();
    h.join().unwrap();

    // 3. `--context-shift` enabled: audio & mixed image+audio over-context still refused pre-PCM.
    let mut m_cs = build_tiny_causal(Device::Cpu, Some(64));
    rustymetal::vision::attach(&mut m_cs, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    rustymetal::audio::attach(&mut m_cs, &tok, &aud_path, ExecMode::Exact).unwrap();
    let mut cs_cfg = ServeConfig { ctx_size: 32, slots: 1, alias: "cs".into(), ..ServeConfig::default() };
    cs_cfg.persist.context_shift = true;
    let (addr_cs, sh_cs, h_cs) = start_server(m_cs, cs_cfg);

    let (code, body) = http_req(addr_cs, "POST", "/v1/chat/completions", &comb_req);
    assert_eq!(code, 400, "--context-shift audio: {body}");
    assert!(body.contains("context_length_exceeded"), "{body}");
    assert!(body.contains("prompt with audio (") && body.contains("exceeds server ctx_size (32)"), "{body}");
    assert!(!body.contains("non-finite"), "{body}");

    let mixed_over = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"{long_txt}"}},{{"type":"image_url","image_url":{{"url":"data:image/bmp;base64,{bmp_b64}"}}}},{{"type":"input_audio","input_audio":{{"data":"{nan_20_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body) = http_req(addr_cs, "POST", "/v1/chat/completions", &mixed_over);
    assert_eq!(code, 400, "--context-shift mixed: {body}");
    assert!(body.contains("context_length_exceeded"), "{body}");
    assert!(body.contains("prompt with images (") && body.contains("exceeds server ctx_size (32)"), "{body}");

    sh_cs.shutdown();
    h_cs.join().unwrap();
}

#[test]
fn chat_audio_exact_parity() {
    let dir = crate::tmp_path::TmpPath::dir("http_chat_audio", "parity");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    let aud_path = dir.join("aud.gguf");
    let save_dir = dir.join("slots");
    std::fs::create_dir_all(&save_dir).unwrap();
    write_tiny_vis_gguf(&vis_path, 16);
    write_audio_gguf(&aud_path, &default_audio_opts(), vec![]);
    let tok = build_chat_omni_tokenizer();

    let pcm_a: Vec<f32> = (0..1600).map(|i| ((i as f32) * 0.09).sin() * 0.4).collect(); // 2 audio tokens
    let pcm_b: Vec<f32> = (0..1600).map(|i| ((i as f32) * 0.21 + 0.7).cos() * 0.35).collect();
    let wav_a = encode_pcm16_wav_16k(&pcm_a);
    let wav_b = encode_pcm16_wav_16k(&pcm_b);
    let wav_a_b64 = b64_bytes(&wav_a);
    let wav_b_b64 = b64_bytes(&wav_b);
    let wav_a_uri = format!("data:audio/wav;base64,{wav_a_b64}");
    let bmp_uri = format!("data:image/bmp;base64,{}", b64_bytes(&encode_24bit_bmp(16, 16)));

    // Build Exact CPU + GPU models with both vision and audio projectors.
    let mut m_cpu = build_tiny_causal(Device::Cpu, Some(128));
    m_cpu.exec_mode = ExecMode::Exact;
    rustymetal::vision::attach(&mut m_cpu, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let st_cpu = rustymetal::audio::attach(&mut m_cpu, &tok, &aud_path, ExecMode::Exact).unwrap();

    let mut m_gpu = build_tiny_causal(Device::Gpu, Some(128));
    m_gpu.exec_mode = ExecMode::Exact;
    rustymetal::vision::attach(&mut m_gpu, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    let st_gpu = rustymetal::audio::attach(&mut m_gpu, &tok, &aud_path, ExecMode::Exact).unwrap();

    // 1. Direct Exact GPU == CPU 0-ULP prefill logits + 4-token greedy decode for audio prompt.
    let raw_req = parse(&format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}},{{"type":"text","text":"hello"}}]}}]}}"#
    ))
    .unwrap();
    let mut a_parts = AudioParts { marker: st_cpu.audio_prompt_marker().unwrap().to_string(), files: Vec::new() };
    let parsed_msgs = parse_messages_multimodal(&raw_req, None, Some(&mut a_parts)).unwrap();
    let render_cfg = rustymetal::serve::chat::ChatRenderConfig::build(&tok, false, true, None, None).unwrap();
    let flat_req = flatten_media_with_audio(&raw_req, None, Some(&a_parts.marker));
    let mut enc_direct = render_cfg
        .encode_openai_request(
            &tok,
            &flat_req,
            &parsed_msgs,
            &[],
            &rustymetal::serve::tools::ToolChoice::Auto,
            rustymetal::serve::tools::ToolFamily::Generic,
            false,
        )
        .unwrap();
    let pad_id = st_cpu.audio_marker_ids().unwrap().1;
    let (mut pa_c, ids_c) = st_cpu.prepare_audio(&wav_a).unwrap();
    let (mut pa_g, ids_g) = st_gpu.prepare_audio(&wav_a).unwrap();
    st_cpu.ensure_audio(&mut pa_c).unwrap();
    st_gpu.ensure_audio(&mut pa_g).unwrap();
    let mut toks_c = enc_direct.tokens.clone();
    let mut toks_g = enc_direct.tokens.clone();
    splice_kind(&mut toks_c, pad_id, &[ids_c], &mut [], "audio", "audio clips").unwrap();
    splice_kind(&mut toks_g, pad_id, &[ids_g], &mut [], "audio", "audio clips").unwrap();
    let mut kc = m_cpu.new_cache();
    let mut kg = m_gpu.new_cache();
    let lc = m_cpu.forward(&toks_c, &mut kc, true).unwrap().to_vec().unwrap();
    let lg = m_gpu.forward(&toks_g, &mut kg, true).unwrap().to_vec().unwrap();
    assert_eq!(bits(&lc), bits(&lg), "Exact chat audio prefill logits GPU == CPU must be 0-ULP");

    let argmax = |v: &[f32]| -> u32 {
        v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
    };
    let mut greedy_ids = vec![argmax(&lc)];
    for _ in 1..4 {
        let last = *greedy_ids.last().unwrap();
        let sc = m_cpu.forward(&[last], &mut kc, true).unwrap().to_vec().unwrap();
        let sg = m_gpu.forward(&[last], &mut kg, true).unwrap().to_vec().unwrap();
        assert_eq!(bits(&sc), bits(&sg), "Exact chat audio decode logits GPU == CPU must be 0-ULP");
        greedy_ids.push(argmax(&sc));
    }
    let want_text = tok.decode(&greedy_ids, true).unwrap();
    assert!(!want_text.is_empty(), "expected non-empty greedy decode");
    enc_direct.tokens = toks_c;

    // 2. Live GPU Exact server (`serve_with_listener`, slot_save enabled for persistence refusal check).
    let mut srv_cfg = ServeConfig { ctx_size: 128, slots: 1, alias: "omni-gpu".into(), ..ServeConfig::default() };
    srv_cfg.persist.slot_save_path = Some(save_dir);
    let (addr, sh, h) = start_server(m_gpu, srv_cfg);

    let req_input_audio = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}},{{"type":"text","text":"hello"}}]}}],"temperature":0,"max_tokens":4,"stream":false}}"#
    );
    let (code, body_ia) = http_req(addr, "POST", "/v1/chat/completions", &req_input_audio);
    assert_eq!(code, 200, "{body_ia}");
    let j_ia = parse(&body_ia).unwrap();
    let text_ia = j_ia.get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").unwrap().as_str().unwrap();
    assert_eq!(text_ia, want_text, "HTTP input_audio greedy must match direct Exact GPU==CPU 0-ULP");
    let prompt_toks_ia = j_ia.get("usage").unwrap().get("prompt_tokens").unwrap().as_u64().unwrap();
    assert_eq!(prompt_toks_ia as usize, enc_direct.tokens.len());

    // `slot_save` refuses KV state holding `AUDIO_BIT` media tokens.
    let (save_code, save_body) = http_req(addr, "POST", "/slots/0?action=save", r#"{"filename":"aud.bin"}"#);
    assert_eq!(save_code, 400, "slot_save with audio KV must refuse: {save_body}");

    // `audio_url` produces identical greedy output AND reuses cached prefix from `input_audio`!
    let req_audio_url = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"audio_url","audio_url":{{"url":"{wav_a_uri}"}}}},{{"type":"text","text":"hello"}}]}}],"temperature":0,"max_tokens":4,"stream":false}}"#
    );
    let (code, body_au) = http_req(addr, "POST", "/v1/chat/completions", &req_audio_url);
    assert_eq!(code, 200, "{body_au}");
    let j_au = parse(&body_au).unwrap();
    let text_au = j_au.get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").unwrap().as_str().unwrap();
    assert_eq!(text_au, want_text, "audio_url must match input_audio");
    let cached_same = j_au.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    assert!(cached_same >= prompt_toks_ia - 1, "same WAV must reuse KV prefix: cached={cached_same}, prompt={prompt_toks_ia}");

    // Turn 2 with same WAV reuses audio span (`cached_tokens > 0`); different WAV does not reuse audio span!
    let turn2_same = format!(
        r#"{{"messages":[
            {{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}},{{"type":"text","text":"hello"}}]}},
            {{"role":"assistant","content":{}}},
            {{"role":"user","content":"more"}}
        ],"temperature":0,"max_tokens":2,"stream":false}}"#,
        rustymetal::json::json_quote(text_ia)
    );
    let (code, body_t2_same) = http_req(addr, "POST", "/v1/chat/completions", &turn2_same);
    assert_eq!(code, 200, "{body_t2_same}");
    let cached_t2_same = parse(&body_t2_same).unwrap().get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    assert!(cached_t2_same >= prompt_toks_ia, "turn-2 same WAV must reuse audio KV: {cached_t2_same} vs {prompt_toks_ia}");

    let req_diff_wav = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_b_b64}","format":"wav"}}}},{{"type":"text","text":"hello"}}]}}],"temperature":0,"max_tokens":2,"stream":false}}"#
    );
    let (code, body_diff) = http_req(addr, "POST", "/v1/chat/completions", &req_diff_wav);
    assert_eq!(code, 200, "{body_diff}");
    let cached_diff = parse(&body_diff).unwrap().get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap();
    let first_audio_idx = enc_direct.tokens.iter().position(|&t| rustymetal::vision::media::is_audio(t)).unwrap();
    assert_eq!(cached_diff as usize, first_audio_idx, "different WAV must reuse 0 audio tokens (break at audio start ID): diff={cached_diff} vs audio_idx={first_audio_idx}");

    // SSE (`stream: true`) matches non-streaming JSON content identically.
    let req_sse = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}},{{"type":"text","text":"hello"}}]}}],"temperature":0,"max_tokens":4,"stream":true,"stream_options":{{"include_usage":true}}}}"#
    );
    let (code, body_sse) = http_req(addr, "POST", "/v1/chat/completions", &req_sse);
    assert_eq!(code, 200, "{body_sse}");
    let mut sse_text = String::new();
    let mut saw_done = false;
    for line in body_sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else { continue };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let chunk = parse(data).unwrap();
        if let Some(c) = chunk
            .get("choices").and_then(Json::as_array).and_then(|a| a.first())
            .and_then(|c| c.get("delta")).and_then(|d| d.get("content")).and_then(Json::as_str)
        {
            sse_text.push_str(c);
        }
    }
    assert!(saw_done, "SSE stream missing [DONE]: {body_sse}");
    assert_eq!(sse_text, want_text, "SSE audio output must match non-streaming Exact output");

    // Mixed `text` + `image_url` + `input_audio` returns HTTP 200.
    let req_mixed = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"text","text":"describe"}},{{"type":"image_url","image_url":{{"url":"{bmp_uri}"}}}},{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}}]}}],"temperature":0,"max_tokens":2,"stream":false}}"#
    );
    let (code, body_mix) = http_req(addr, "POST", "/v1/chat/completions", &req_mixed);
    assert_eq!(code, 200, "mixed image+audio: {body_mix}");
    let mix_prompt = parse(&body_mix).unwrap().get("usage").unwrap().get("prompt_tokens").unwrap().as_u64().unwrap();
    assert!(mix_prompt > prompt_toks_ia, "mixed image+audio must expand both modalities");

    sh.shutdown();
    h.join().unwrap();

    // 3. Multi-model router: routes audio to audio-equipped alias and refuses text-only sibling.
    let m_text = build_tiny_causal(Device::Cpu, Some(128));
    let cfg_aud = ModelEntryConfig::from_serve(
        "aud-model",
        Some(PathBuf::from("/virtual/aud")),
        ServeConfig { ctx_size: 128, slots: 1, ..ServeConfig::default() },
    );
    let cfg_txt = ModelEntryConfig::from_serve(
        "txt-model",
        Some(PathBuf::from("/virtual/txt")),
        ServeConfig { ctx_size: 128, slots: 1, ..ServeConfig::default() },
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (rtx, rrx) = mpsc::channel();
    let rhandle = std::thread::spawn(move || {
        let _ = serve_router_preloaded(
            listener,
            RouterConfig::default(),
            vec![
                PreloadedModel { cfg: cfg_aud, model: m_cpu, draft: None, tok: build_chat_omni_tokenizer() },
                PreloadedModel { cfg: cfg_txt, model: m_text, draft: None, tok: build_chat_omni_tokenizer() },
            ],
            Vec::new(),
            Some(rtx),
        )
        .unwrap();
    });
    let rsh = rrx.recv().unwrap();
    let raddr = rsh.local_addr();

    let req_r_aud = format!(
        r#"{{"model":"aud-model","messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}},{{"type":"text","text":"hello"}}]}}],"temperature":0,"max_tokens":4,"stream":false}}"#
    );
    let (code, body_ra) = http_req(raddr, "POST", "/v1/chat/completions", &req_r_aud);
    assert_eq!(code, 200, "router aud-model: {body_ra}");
    let text_ra = parse(&body_ra).unwrap().get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    assert_eq!(text_ra, want_text, "router audio output must match direct Exact 0-ULP");

    let req_r_txt = format!(
        r#"{{"model":"txt-model","messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_a_b64}","format":"wav"}}}}]}}]}}"#
    );
    let (code, body_rt) = http_req(raddr, "POST", "/v1/chat/completions", &req_r_txt);
    assert_eq!(code, 400, "router txt-model: {body_rt}");
    assert!(body_rt.contains(NO_AUDIO_PROJECTOR), "router txt-model: {body_rt}");

    rsh.shutdown();
    rhandle.join().unwrap();
}

#[test]
fn chat_media_context_shift_caps_decode_and_never_shifts() {
    let dir = crate::tmp_path::TmpPath::dir("http_chat_audio", "ctx_shift_fail_closed");
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    let aud_path = dir.join("aud.gguf");
    write_tiny_vis_gguf(&vis_path, 16);
    write_audio_gguf(&aud_path, &default_audio_opts(), vec![]);
    let tok = build_chat_omni_tokenizer();

    let pcm: Vec<f32> = (0..1600).map(|i| ((i as f32) * 0.13).sin() * 0.35).collect(); // 2 audio tokens
    let wav_b64 = b64_bytes(&encode_pcm16_wav_16k(&pcm));
    let ctx_size = 32usize;
    let pad_text = "hello ".repeat(20); // prompt=29 -> 29 + SHIFT_MARGIN > 32, leaves 3 completion tokens
    let media_req = format!(
        r#"{{"messages":[{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"{wav_b64}","format":"wav"}}}},{{"type":"text","text":"{pad_text}"}}]}}],"temperature":0,"max_tokens":20,"stream":false}}"#
    );

    // 1. Baseline server with `--context-shift` OFF (Exact mode).
    let mut m_off = build_tiny_causal(Device::Cpu, Some(64));
    m_off.exec_mode = ExecMode::Exact;
    rustymetal::vision::attach(&mut m_off, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    rustymetal::audio::attach(&mut m_off, &tok, &aud_path, ExecMode::Exact).unwrap();
    let (addr_off, sh_off, h_off) = start_server(
        m_off,
        ServeConfig { ctx_size, slots: 1, alias: "cs-off".into(), ..ServeConfig::default() },
    );
    let (code_off, body_off) = http_req(addr_off, "POST", "/v1/chat/completions", &media_req);
    assert_eq!(code_off, 200, "cs-off: {body_off}");
    let j_off = parse(&body_off).unwrap();
    let text_off = j_off.get("choices").unwrap().as_array().unwrap()[0]
        .get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    sh_off.shutdown();
    h_off.join().unwrap();

    // 2. Server with `--context-shift` ON (Exact mode): media request caps at ctx_size - prompt_len,
    //    never shifts, matches `--context-shift` OFF identically, and leaves `n_past <= ctx_size`.
    let mut m_on = build_tiny_causal(Device::Cpu, Some(64));
    m_on.exec_mode = ExecMode::Exact;
    rustymetal::vision::attach(&mut m_on, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
    rustymetal::audio::attach(&mut m_on, &tok, &aud_path, ExecMode::Exact).unwrap();
    let mut cs_cfg = ServeConfig { ctx_size, slots: 1, alias: "cs-on".into(), ..ServeConfig::default() };
    cs_cfg.persist.context_shift = true;
    cs_cfg.persist.n_keep = 4;
    let (addr_on, sh_on, h_on) = start_server(m_on, cs_cfg);

    let (code_on, body_on) = http_req(addr_on, "POST", "/v1/chat/completions", &media_req);
    assert_eq!(code_on, 200, "cs-on media: {body_on}");
    let j_on = parse(&body_on).unwrap();
    let choice = &j_on.get("choices").unwrap().as_array().unwrap()[0];
    let text_on = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap();
    let finish = choice.get("finish_reason").unwrap().as_str().unwrap();
    let usage = j_on.get("usage").unwrap();
    let prompt_toks = usage.get("prompt_tokens").unwrap().as_u64().unwrap() as usize;
    let comp_toks = usage.get("completion_tokens").unwrap().as_u64().unwrap() as usize;
    assert!(prompt_toks < ctx_size && prompt_toks + 5 > ctx_size, "expected prompt near ctx_size: {prompt_toks}/{ctx_size}");
    assert_eq!(finish, "length", "media decode must stop at ctx_size: {body_on}");
    assert_eq!(comp_toks, ctx_size - prompt_toks, "completion must equal ctx_size - prompt_len: {body_on}");
    assert_eq!(text_on, text_off, "unshifted Exact media output must match --context-shift OFF");

    let (s_code, s_body) = http_req(addr_on, "GET", "/slots", "");
    assert_eq!(s_code, 200, "GET /slots: {s_body}");
    let n_past = parse(&s_body).unwrap().as_array().unwrap()[0].get("n_past").unwrap().as_u64().unwrap() as usize;
    assert!(n_past <= ctx_size, "media slot must never grow past ctx_size: n_past={n_past}, ctx_size={ctx_size}");

    // 3. Follow-up text-only request on the SAME slot rewinds past media and shifts past `ctx_size`.
    let text_prompt = "alpha ".repeat(14);
    let text_req = format!(
        r#"{{"messages":[{{"role":"user","content":"{text_prompt}"}}],"temperature":0,"max_tokens":20,"stream":false}}"#
    );
    let (t_code, t_body) = http_req(addr_on, "POST", "/v1/chat/completions", &text_req);
    assert_eq!(t_code, 200, "follow-up text-only shift: {t_body}");
    let j_t = parse(&t_body).unwrap();
    let t_usage = j_t.get("usage").unwrap();
    let t_prompt = t_usage.get("prompt_tokens").unwrap().as_u64().unwrap() as usize;
    let t_comp = t_usage.get("completion_tokens").unwrap().as_u64().unwrap() as usize;
    assert_eq!(t_comp, 20, "follow-up text-only request must decode full 20 tokens via shift: {t_body}");
    assert!(t_prompt + t_comp > ctx_size, "expected text-only request to shift past ctx_size ({t_prompt} + {t_comp} <= {ctx_size})");

    sh_on.shutdown();
    h_on.join().unwrap();
}
