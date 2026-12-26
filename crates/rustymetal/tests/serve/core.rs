//! Integration tests for `rustymetal::serve`: 2-slot concurrent HTTP inference (`stream: true` SSE
//! and `stream: false` JSON), multi-turn KV prefix cache reuse, `<think>...</think>`
//! `reasoning_content` splitting, stop-string holdback, and fail-closed HTTP error handling.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::gguf::{ArrayValue, Header, Value};
use rustymetal::json;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::chat::{StopMatcher, ThinkSplitter, ThoughtProtocol, TokenStreamDecoder, default_stop_token_ids};
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::mpsc;

const V: usize = 264;
const D: usize = 32;
const F: usize = 64;

fn gpt2_byte_char(b: u8) -> char {
    let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    if direct {
        b as char
    } else {
        let mut idx = 0u32;
        for prev in 0..b {
            let p_dir = (33..=126).contains(&prev) || (161..=172).contains(&prev) || prev >= 174;
            if !p_dir {
                idx += 1;
            }
        }
        char::from_u32(256 + idx).unwrap()
    }
}

pub(super) fn build_chatml_tokenizer() -> Tokenizer {
    let specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"];
    assert_eq!(256 + specials.len(), V);
    byte_tokenizer(&specials, 257)
}

fn byte_tokenizer(specials: &[&str], eos: u32) -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    tokens.extend(specials.iter().map(|&s| s.to_string()));
    let mut types = vec![1i32; 256];
    types.resize(tokens.len(), 3);
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

fn weight_rng(mut state: u64) -> impl FnMut(f32, f32) -> f32 {
    move |scale: f32, center: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    }
}

fn printable_head(dev: Device, mut next_f32: impl FnMut(f32, f32) -> f32) -> Array {
    let mut values = Vec::with_capacity(V * D);
    for row in 0..V {
        let (scale, center) = if (97..=122).contains(&row) { (0.8, 0.15) } else { (0.05, -0.4) };
        values.extend((0..D).map(|_| next_f32(scale, center)));
    }
    Array::from_slice(&values, &[V, D], dev).unwrap().try_astype(Dtype::BF16).unwrap()
}

pub(super) fn build_tiny_model(dev: Device) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut next_f32 = weight_rng(0x5EED_CAFE_1234_5678);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.4, 0.0);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.k_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.v_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.o_proj.weight"), &[D, D], 0.25, 0.0);
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.25, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.25, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.25, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    // Bias printable ASCII letters ('a'..'z' = token IDs 97..122) higher in `lm_head` so decoded
    // completions are clean multi-token UTF-8 text without premature EOS.
    arrays.insert("lm_head.weight".into(), printable_head(dev, next_f32));
    LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap()
}

fn spawn_test_server(cfg: ServeConfig) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    spawn_model_server(cfg, || build_tiny_model(Device::Gpu))
}

fn spawn_model_server(cfg: ServeConfig, build: impl FnOnce() -> LlamaModel + Send + 'static) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let tok = build_chatml_tokenizer();
        let model = build();
        let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
    });
    let handle = rx.recv().unwrap();
    (handle, jh)
}

fn raw_http(addr: std::net::SocketAddr, method: &str, path: &str, auth: Option<&str>, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let auth_hdr = auth.map_or_else(String::new, |k| format!("Authorization: Bearer {k}\r\n"));
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let status_line = head.lines().next().unwrap();
    let code: u16 = status_line.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

#[test]
fn think_splitter_and_stop_matcher_handle_byte_by_byte_boundaries() {
    // 1. `<think>...</think>` split byte-by-byte without leaking tag fragments.
    let mut ts = ThinkSplitter::new(true, false);
    let sample = "<think>\nstep 1 -> step 2</think>\nFinal answer!";
    let (mut r_all, mut c_all) = (String::new(), String::new());
    for ch in sample.chars() {
        let mut buf = [0u8; 4];
        let (r, c) = ts.push(ch.encode_utf8(&mut buf));
        r_all.push_str(&r);
        c_all.push_str(&c);
    }
    let (rf, cf) = ts.finish();
    r_all.push_str(&rf);
    c_all.push_str(&cf);
    assert_eq!(r_all, "step 1 -> step 2");
    assert_eq!(c_all, "Final answer!");

    // 2. Prefilled `<think>` (Qwen4 / R1 style).
    let mut ts2 = ThinkSplitter::new(true, true);
    let (mut r2, mut c2) = (String::new(), String::new());
    for piece in ["plan ", "A</th", "ink>\n\nHello"] {
        let (r, c) = ts2.push(piece);
        r2.push_str(&r);
        c2.push_str(&c);
    }
    let (rf2, cf2) = ts2.finish();
    r2.push_str(&rf2);
    c2.push_str(&cf2);
    assert_eq!(r2, "plan A");
    assert_eq!(c2, "Hello");

    // 3. StopMatcher holds back partial prefix of `"\nUser:"` and truncates cleanly on match.
    let mut sm = StopMatcher::new(vec!["\nUser:".into()]);
    let mut acc = String::new();
    let mut out = String::new();
    for piece in ["Hi there", "\nUs", "er: ignored"] {
        acc.push_str(piece);
        let (delta, hit) = sm.step(&acc);
        out.push_str(&delta);
        if hit {
            break;
        }
    }
    assert_eq!(out, "Hi there");
    // Non-monotonic UTF-8 char-boundary safety: must never panic if caller passes a different UTF-8 string.
    let mut sm_utf8 = StopMatcher::new(vec![]);
    let _ = sm_utf8.step("ab");
    assert_eq!(sm_utf8.step("aé"), (String::new(), false));

    // MuseAtem must pass the first eot (to=self) and stop on the second (to=user).
    let tok = byte_tokenizer(&[
        "<|start|>", "<|message|>", "<|eot|>", "<|channel>", "<channel|>", "<turn|>",
        "<|message_thought|>", "<|message_model|>", "<|content_text|>", "<|end_message|>", "<|content_model_end_sampling|>",
    ], 258);
    let stops = default_stop_token_ids(&tok);
    let id = |token| tok.token_to_id(token).unwrap();
    for (protocol, input, expected_reasoning, expected_content) in [
        (ThoughtProtocol::MuseAtem {
            msg_id: id("<|message|>"), eot_id: id("<|eot|>"), eom_id: tok.token_to_id("<|eom|>"),
        }, " to=self<|message|>plan<|eot|><|start|>assistant to=user<|message|>Hi!<|eot|>", "plan", "Hi!"),
        (ThoughtProtocol::GemmaChannel {
            open_id: id("<|channel>"), close_id: id("<channel|>"),
        }, "<|channel>thought\ndeep<channel|>42<turn|>", "deep", "42"),
        (ThoughtProtocol::Inkling2 {
            thought_id: id("<|message_thought|>"), model_id: id("<|message_model|>"),
            content_id: tok.token_to_id("<|content_text|>"), end_msg_id: id("<|end_message|>"),
            end_sample_id: tok.token_to_id("<|content_model_end_sampling|>"),
        }, "<|message_thought|><|content_text|>think<|end_message|><|message_model|><|content_text|>ans<|content_model_end_sampling|>", "think", "ans"),
    ] {
        let mut decoder = TokenStreamDecoder::new(protocol, true, vec![]);
        let (mut reasoning, mut content, mut stopped) = (String::new(), String::new(), false);
        for id in tok.encode(input, false).unwrap() {
            let step = decoder.push_token(&tok, &stops, id).unwrap();
            reasoning.push_str(&step.reasoning_delta);
            content.push_str(&step.content_delta);
            if step.stopped {
                stopped = true;
                break;
            }
        }
        assert!(stopped, "{input}");
        assert_eq!(reasoning, expected_reasoning, "{input}");
        assert_eq!(content, expected_content, "{input}");
    }
}

fn cached_tokens(reply: &json::Json) -> u64 {
    reply.get("usage").unwrap().get("prompt_tokens_details").unwrap().get("cached_tokens").unwrap().as_u64().unwrap()
}

fn chat_content(reply: &json::Json) -> &str {
    reply.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().get("content").unwrap().as_str().unwrap()
}

#[test]
fn multi_slot_http_server_concurrent_chat_sse_prefix_reuse_and_errors() {
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 2,
        ctx_size: 128,
        prefill_chunk: 4,
        default_max_tokens: 12,
        alias: "qwen4-test".into(),
        api_key: Some("secret-key".into()),
        reasoning_split: true,
        kv_config: KvCacheConfig::default(), mtp_draft_k: None, ..ServeConfig::default()
    };
    let (handle, jh) = spawn_test_server(cfg);
    let addr = handle.local_addr();

    // 1. CORS preflight needs no auth; protected GET without key returns 401.
    let (code_opt, _) = raw_http(addr, "OPTIONS", "/v1/chat/completions", None, "");
    assert_eq!(code_opt, 204);
    let (code_unauth, _) = raw_http(addr, "GET", "/health", None, "");
    assert_eq!(code_unauth, 401);

    // 2. Metadata endpoints (`/health`, `/v1/models`, `/props`, `/slots`).
    let (c_h, b_h) = raw_http(addr, "GET", "/health", Some("secret-key"), "");
    assert_eq!(c_h, 200);
    assert_eq!(json::parse(&b_h).unwrap().get("status").unwrap().as_str(), Some("ok"));

    let (c_m, b_m) = raw_http(addr, "GET", "/v1/models", Some("secret-key"), "");
    assert_eq!(c_m, 200);
    let jm = json::parse(&b_m).unwrap();
    assert_eq!(jm.get("data").unwrap().as_array().unwrap()[0].get("id").unwrap().as_str(), Some("qwen4-test"));

    let (c_p, b_p) = raw_http(addr, "GET", "/props", Some("secret-key"), "");
    assert_eq!(c_p, 200);
    let jp = json::parse(&b_p).unwrap();
    assert_eq!(jp.get("total_slots").unwrap().as_u64(), Some(2));
    assert_eq!(
        jp.get("default_generation_settings").unwrap().get("n_ctx").unwrap().as_u64(),
        Some(128)
    );

    let (c_s, b_s) = raw_http(addr, "GET", "/slots", Some("secret-key"), "");
    assert_eq!(c_s, 200);
    assert_eq!(json::parse(&b_s).unwrap().as_array().unwrap().len(), 2);

    // 3. Fire 2 simultaneous `/v1/chat/completions` requests across the 2 slots:
    //    - Thread A: `stream: true` SSE with `stream_options.include_usage = true`
    //    - Thread B: `stream: false` JSON with structured `content: [{"type":"text","text":...}]`
    let t_sse = std::thread::spawn(move || {
        let req = r#"{"model":"qwen4-test","stream":true,"stream_options":{"include_usage":true},"temperature":0.0,"max_tokens":10,"messages":[{"role":"user","content":"Alpha prompt"}]}"#;
        raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), req)
    });
    let t_json = std::thread::spawn(move || {
        let req = r#"{"model":"qwen4-test","stream":false,"temperature":0.0,"max_tokens":10,"messages":[{"role":"user","content":[{"type":"text","text":"Alpha prompt"}]}]}"#;
        raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), req)
    });
    let (code_sse, body_sse) = t_sse.join().unwrap();
    let (code_js, body_js) = t_json.join().unwrap();
    assert_eq!(code_sse, 200);
    assert_eq!(code_js, 200);

    // Parse SSE stream and verify its assembled text equals the concurrent non-streaming JSON!
    let mut sse_text = String::new();
    let mut saw_done = false;
    let mut saw_usage = false;
    for line in body_sse.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            break;
        }
        let cj = json::parse(data).unwrap();
        if cj.get("usage").is_some() {
            // The usage arrives alone, after the finish chunk, with empty `choices`.
            assert!(cj.get("choices").and_then(json::Json::as_array).is_some_and(<[json::Json]>::is_empty), "{data}");
            saw_usage = true;
        }
        if let Some(txt) = cj
            .get("choices")
            .and_then(json::Json::as_array)
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(json::Json::as_str)
        {
            sse_text.push_str(txt);
        }
    }
    assert!(saw_done, "SSE stream missing [DONE]: {body_sse}");
    assert!(saw_usage, "SSE stream missing usage chunk: {body_sse}");

    let j_resp = json::parse(&body_js).unwrap();
    let json_text = chat_content(&j_resp);
    assert!(!json_text.is_empty());
    assert_eq!(sse_text, json_text, "concurrent 2-slot SSE vs JSON greedy outputs diverged");

    // 4. Multi-turn KV prefix cache reuse: send Turn 2 continuing Turn 1 (`Alpha prompt` +
    //    `json_text`) and verify `cached_tokens > 0` AND bit-identical completion to a fresh slot!
    let turn2_body = format!(
        "{{\"stream\":false,\"temperature\":0.0,\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":\"Alpha prompt\"}},{{\"role\":\"assistant\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Follow up\"}}]}}",
        rustymetal::serve::chat::json_quote(json_text)
    );
    let (c_t2, b_t2) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &turn2_body);
    assert_eq!(c_t2, 200);
    let j_t2 = json::parse(&b_t2).unwrap();
    let cached = cached_tokens(&j_t2);
    assert!(cached > 0, "expected multi-turn prefix cache hit (cached_tokens > 0), got {b_t2}");

    // 5. Raw `/v1/completions` SSE with `include_usage: true` + `n_predict: -1` vs negative `max_tokens`.
    let raw_sse_req = r#"{"prompt":"Hello","stream":true,"stream_options":{"include_usage":true},"max_tokens":4}"#;
    let (c_raw, b_raw) = raw_http(addr, "POST", "/v1/completions", Some("secret-key"), raw_sse_req);
    assert_eq!(c_raw, 200);
    assert!(b_raw.contains("\"usage\":"), "raw SSE missing usage: {b_raw}");
    let (c_neg_max, _) = raw_http(addr, "POST", "/v1/completions", Some("secret-key"), r#"{"prompt":"Hello","max_tokens":-5}"#);
    assert_eq!(c_neg_max, 400);

    // 6. Fail-closed HTTP parser & errors: >128 headers -> 400, duplicate Content-Length -> 400,
    //    context overflow -> 400, unknown path -> 404.
    {
        let mut s = TcpStream::connect(addr).unwrap();
        let mut hdrs = String::from("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret-key\r\n");
        for i in 0..130 {
            hdrs.push_str(&format!("X-Extra-{i}: v\r\n"));
        }
        hdrs.push_str("\r\n");
        s.write_all(hdrs.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400 "), "expected 400 on >128 headers, got {resp}");
    }
    {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(
            b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        assert!(resp.starts_with("HTTP/1.1 400 "), "expected 400 on duplicate Content-Length, got {resp}");
    }
    let huge = "x".repeat(200);
    let over_req = format!("{{\"messages\":[{{\"role\":\"user\",\"content\":{}}}]}}", rustymetal::serve::chat::json_quote(&huge));
    let (c_over, _) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &over_req);
    assert_eq!(c_over, 400);
    let (c_404, _) = raw_http(addr, "GET", "/v1/nonexistent", Some("secret-key"), "");
    assert_eq!(c_404, 404);

    // Independent requests share system KV and match a cold greedy run.
    let system = "You are an SEC 10-K equity analyst. Extract GAAP figures.";
    let system_chat = |user, cache_prompt| {
        let quote = rustymetal::serve::chat::json_quote;
        let req = format!(
            r#"{{"stream":false,"cache_prompt":{cache_prompt},"temperature":0.0,"max_tokens":6,"messages":[{{"role":"system","content":{}}},{{"role":"user","content":{}}}]}}"#,
            quote(system), quote(user),
        );
        let (code, body) = raw_http(addr, "POST", "/v1/chat/completions", Some("secret-key"), &req);
        assert_eq!(code, 200, "{body}");
        json::parse(&body).unwrap()
    };
    system_chat("Filing A: revenue 120M", true);
    let warm = system_chat("Filing B: revenue 95M", true);
    let cold = system_chat("Filing B: revenue 95M", false);
    assert!(cached_tokens(&warm) > 10, "expected shared system-prompt KV reuse > 10 tokens, got {warm:?}");
    assert_eq!(cached_tokens(&cold), 0);
    assert_eq!(chat_content(&warm), chat_content(&cold), "shared system-prompt reuse changed greedy completion");

    // 8. Invalid `cache_prefix_tokens` (>= prompt tokens) fails closed with 400.
    let (c_bad_pfx, _) = raw_http(addr, "POST", "/v1/completions", Some("secret-key"), r#"{"prompt":"Hi","cache_prefix_tokens":50,"max_tokens":2}"#);
    assert_eq!(c_bad_pfx, 400);

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn hybrid_recurrent_server_reuses_system_prompt_cache_control_and_learned_prefixes_bit_exact() {
    // Build a 2-layer Qwen3.5 hybrid (`GatedDeltaNet` recurrent state + full GQA attention) so
    // `slot.cache.has_recurrent_state() == true`, exercising `KvPrefixSnapshot` (`system_anchor`,
    // `cache_control` `shared_anchor`, automatic LCP `learned_at`, and stale-anchor invalidation).
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3_5ForCausalLM"],
            "model_type": "qwen3_5_text",
            "hidden_size": {D},
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "partial_rotary_factor": 0.5,
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4
        }}"#
    );
    let m_cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut next_f32 = weight_rng(0x4859_4252_4944_0001);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], dt: Dtype, scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, Device::Gpu).unwrap().try_astype(dt).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], Dtype::BF16, 0.4, 0.0);
    // Layer 0: GatedDeltaNet (`linear_attention`, conv_dim = 2*32 + 32 = 96)
    put("model.layers.0.input_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.0.linear_attn.in_proj_qkv.weight".into(), &[96, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_z.weight".into(), &[32, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_b.weight".into(), &[2, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.in_proj_a.weight".into(), &[2, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.conv1d.weight".into(), &[96, 1, 4], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.linear_attn.dt_bias".into(), &[2], Dtype::F32, 0.1, 0.1);
    put("model.layers.0.linear_attn.A_log".into(), &[2], Dtype::F32, 0.1, 0.5);
    put("model.layers.0.linear_attn.norm.weight".into(), &[16], Dtype::F32, 0.1, 1.0);
    put("model.layers.0.linear_attn.out_proj.weight".into(), &[D, 32], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.post_attention_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.0.mlp.gate_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.up_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.0.mlp.down_proj.weight".into(), &[D, F], Dtype::BF16, 0.2, 0.0);
    // Layer 1: gated full attention (`attn_output_gate = true`, so q_proj has 2 * H * hd = 64 rows)
    put("model.layers.1.input_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.self_attn.q_proj.weight".into(), &[64, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.k_proj.weight".into(), &[32, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.v_proj.weight".into(), &[32, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.o_proj.weight".into(), &[D, 32], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.self_attn.q_norm.weight".into(), &[16], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.self_attn.k_norm.weight".into(), &[16], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.post_attention_layernorm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    put("model.layers.1.mlp.gate_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.mlp.up_proj.weight".into(), &[F, D], Dtype::BF16, 0.2, 0.0);
    put("model.layers.1.mlp.down_proj.weight".into(), &[D, F], Dtype::BF16, 0.2, 0.0);
    put("model.norm.weight".into(), &[D], Dtype::F32, 0.1, 0.0);
    arrays.insert("lm_head.weight".into(), printable_head(Device::Gpu, next_f32));
    let cfg = ServeConfig {
        host: "127.0.0.1".into(), port: 0, slots: 1, ctx_size: 256, prefill_chunk: 5,
        default_max_tokens: 6, alias: "hybrid-test".into(), reasoning_split: false,
        ..Default::default()
    };
    let (handle, jh) = spawn_model_server(cfg, move || {
        LlamaModel::from_weights(m_cfg, &Weights::from_parts(arrays, HashMap::new()), Device::Gpu).unwrap()
    });
    let addr = handle.local_addr();

    let run_chat = |body: &str| -> (u64, String) {
        let (code, resp) = raw_http(addr, "POST", "/v1/chat/completions", None, body);
        assert_eq!(code, 200, "unexpected HTTP {code}: {resp}");
        let j = json::parse(&resp).unwrap();
        (cached_tokens(&j), chat_content(&j).to_string())
    };

    let chat = |sys: &str, user: &str, max_tokens, cache_prompt| {
        let quote = rustymetal::serve::chat::json_quote;
        run_chat(&format!(
            r#"{{"cache_prompt":{cache_prompt},"temperature":0.0,"max_tokens":{max_tokens},"messages":[{{"role":"system","content":{}}},{{"role":"user","content":{}}}]}}"#,
            quote(sys), quote(user),
        ))
    };
    // The prompt retry hits prompt_anchor; a changed body only hits system_anchor.
    let v1 = "System rubric v1";
    let (c1, out1) = chat(v1, "Filing one long body", 5, true);
    assert_eq!(c1, 0);
    let (c1_retry, out1_retry) = chat(v1, "Filing one long body", 5, true);
    assert_eq!(out1_retry, out1, "hybrid prompt_anchor retry diverged");
    let (c2, out2_reused) = chat(v1, "Filing two", 5, true);
    assert!(c2 > 10 && c1_retry > c2 + 15, "expected prompt_anchor retry ({c1_retry}) > system_anchor ({c2}) > 10");
    let (c2_cold, out2_cold) = chat(v1, "Filing two", 5, false);
    assert_eq!(c2_cold, 0);
    assert_eq!(out2_reused, out2_cold, "hybrid system_anchor rewind diverged from cold cache");

    // cache_control marks a shared preamble inside user content.
    run_chat(r#"{"temperature":0.0,"max_tokens":5,"messages":[{"role":"system","content":"System rubric v1"},{"role":"user","content":[{"type":"text","text":"Item 7 MD&A Consolidated Revenue 2026: ","cache_control":{"type":"ephemeral"}},{"type":"text","text":"Q1?"}]}]}"#);
    let q2 = "Item 7 MD&A Consolidated Revenue 2026: Q2?";
    let (c_cc, out_cc_reused) = chat(v1, q2, 5, true);
    assert!(c_cc > c2 + 20, "expected cache_control shared_anchor ({c_cc}) > system_anchor ({c2})");
    let (_, out_cc_cold) = chat(v1, q2, 5, false);
    assert_eq!(out_cc_reused, out_cc_cold, "hybrid cache_control shared_anchor diverged from cold cache");

    // The new system prompt invalidates the old anchor, then the shared prefix is learned.
    let v2 = "System rubric v2";
    let (l1, _) = chat(v2, "Balance Sheet Total Assets 999B: Ask A", 4, true);
    assert_eq!(l1, 0, "new system prompt must not reuse stale v1 anchor");
    let (l2, _) = chat(v2, "Balance Sheet Total Assets 999B: Ask B", 4, true);
    let (l3, out_l3) = chat(v2, "Balance Sheet Total Assets 999B: Ask C", 4, true);
    assert!(l2 > 10 && l3 > l2 + 20, "expected learned shared_anchor l3 ({l3}) > system_anchor l2 ({l2})");
    let (_, out_l3_cold) = chat(v2, "Balance Sheet Total Assets 999B: Ask C", 4, false);
    assert_eq!(out_l3, out_l3_cold, "hybrid learned shared_anchor diverged from cold cache");

    handle.shutdown();
    jh.join().unwrap();
}

#[test]
fn cross_slot_cow_radix_prefix_cache_and_lossless_speculative_verification_are_bit_exact() {
    let cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 2,
        ctx_size: 256,
        prefill_chunk: 8,
        default_max_tokens: 16,
        alias: "radix-spec-test".into(),
        api_key: None,
        reasoning_split: false,
        kv_config: KvCacheConfig::default(), mtp_draft_k: None, ..ServeConfig::default()
    };
    let (handle, jh) = spawn_test_server(cfg);
    let addr = handle.local_addr();

    // Warm a shared prefix, then diverge on two slots with repeated N-grams for prompt lookup.
    let sys = "Shared multi-slot Copy-on-Write RAG system preamble for 2026 GAAP filings.";
    let chat = move |user: &str, max_tokens, temperature, seed: Option<u64>, cache_prompt| {
        let seed_field = seed.map_or_else(String::new, |seed| format!(r#","seed":{seed}"#));
        let quote = rustymetal::serve::chat::json_quote;
        let req = format!(
            r#"{{"stream":false,"cache_prompt":{cache_prompt},"temperature":{temperature},"max_tokens":{max_tokens}{seed_field},"messages":[{{"role":"system","content":{}}},{{"role":"user","content":{}}}]}}"#,
            quote(sys), quote(user),
        );
        let (status, body) = raw_http(addr, "POST", "/v1/chat/completions", None, &req);
        assert_eq!(status, 200, "{body}");
        json::parse(&body).unwrap()
    };
    chat("Warmup", 4, 0.0, None, true);
    let greedy = "Doc A: abcde abcde abcde xyz";
    let sampled = "Doc B: pqrst pqrst pqrst uvw";
    let t0 = std::thread::spawn(move || chat(greedy, 14, 0.0, None, true));
    let t1 = std::thread::spawn(move || chat(sampled, 14, 0.6, Some(12345), true));
    let (j0, j1) = (t0.join().unwrap(), t1.join().unwrap());
    let (cached0, cached1) = (cached_tokens(&j0), cached_tokens(&j1));
    assert!(cached0 > 15 && cached1 > 15, "both concurrent slots must hit cross-slot CoW RadixPrefixCache: got ({cached0}, {cached1})");

    let cold0 = chat(greedy, 14, 0.0, None, false);
    let cold1 = chat(sampled, 14, 0.6, Some(12345), false);
    assert_eq!(chat_content(&j0), chat_content(&cold0), "CoW radix + speculative lookup altered greedy output");
    assert_eq!(chat_content(&j1), chat_content(&cold1), "CoW radix + speculative lookup altered seeded Philox sampled output");

    handle.shutdown();
    jh.join().unwrap();
}

fn slot_checksum(data: &[u8]) -> [u8; 8] {
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29) ^ 0xff51_afd7_ed55_8ccd;
    let (words, rest) = data.as_chunks::<8>();
    let hash = words.iter().fold(0x9e37_79b9_7f4a_7c15, |h, &w| mix(h, u64::from_le_bytes(w)));
    let mut tail = [0; 8];
    tail[..rest.len()].copy_from_slice(rest);
    mix(mix(hash, u64::from_le_bytes(tail)), data.len() as u64).to_le_bytes()
}

fn append_slot_array(bytes: &mut Vec<u8>, shape: &[usize], dtype: Dtype) {
    let tag = match dtype {
        Dtype::F32 => 0,
        Dtype::F16 => 1,
        _ => panic!("unsupported fixture dtype {dtype:?}"),
    };
    bytes.extend([1, tag, shape.len() as u8]); // present, dtype, rank
    for &dim in shape {
        bytes.extend((dim as u64).to_le_bytes());
    }
    bytes.push(u8::MAX); // no trimming
    bytes.extend(0u64.to_le_bytes());
    let payload = shape.iter().product::<usize>() * dtype.size();
    bytes.extend((payload as u64).to_le_bytes());
    bytes.resize(bytes.len() + payload, 0);
}

#[test]
fn slot_restore_checks_nemochonk_mtp_bytes_even_when_mtp_is_disabled() {
    let dir = crate::tmp_path::TmpPath::dir("serve", "nemochonk-mtp-slot");
    let cfg = ServeConfig {
        slots: 1, ctx_size: 128, mtp_draft_k: Some(0),
        persist: rustymetal::serve::PersistConfig { slot_save_path: Some(dir.to_path_buf()), ..Default::default() },
        ..Default::default()
    };
    let (handle, server) = spawn_model_server(cfg, || build_tiny_model(Device::Cpu));
    let addr = handle.local_addr();
    let slot = |action| raw_http(addr, "POST", &format!("/slots/0?action={action}"), None, r#"{"filename":"slot.bin"}"#);
    let (code, reply) = raw_http(addr, "POST", "/v1/completions", None, r#"{"prompt":"Warm slot","max_tokens":1}"#);
    assert_eq!(code, 200, "{reply}");
    let (code, reply) = slot("save");
    assert_eq!(code, 200, "{reply}");
    assert!(json::parse(&reply).unwrap().get("n_saved").unwrap().as_u64().unwrap() > 0);
    let file = dir.join("slot.bin");
    let trunk = std::fs::read(&file).unwrap();
    // Locate the section count by walking the saved slot's header (magic, version, kind, fingerprint, tokens).
    let count_at = [1, 1, 4].into_iter().fold(12, |at, item_width| {
        let n = u64::from_le_bytes(trunk[at..at + 8].try_into().unwrap()) as usize;
        at + 8 + n * item_width
    });
    assert_eq!(&trunk[count_at..count_at + 8], &1u64.to_le_bytes());
    let section_at = trunk.len() - 8;
    let kv = [1, 1, 1, 2];
    let idx = [1, 1, 2];
    let with_mtp = |len: u64, v_shape: &[usize], v_dtype, idx_dtype, include_kv| {
        let mut bytes = trunk[..section_at].to_vec();
        bytes[count_at..count_at + 8].copy_from_slice(&2u64.to_le_bytes());
        let name = b"mtp_nemochonk";
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name);
        bytes.push(0); // no last hidden residual
        bytes.extend(len.to_le_bytes());
        if include_kv {
            append_slot_array(&mut bytes, &kv, Dtype::F32);
            append_slot_array(&mut bytes, v_shape, v_dtype);
        } else {
            bytes.extend([0, 0]);
        }
        append_slot_array(&mut bytes, &idx, idx_dtype);
        bytes.extend(slot_checksum(&bytes));
        bytes
    };
    let valid = with_mtp(1, &kv, Dtype::F32, Dtype::F32, true);
    let restore = |bytes: &[u8]| {
        std::fs::write(&file, bytes).unwrap();
        slot("restore")
    };
    for end in section_at..valid.len() {
        let (code, reply) = restore(&valid[..end]);
        assert_eq!(code, 500, "truncation at {end}: {reply}");
        assert!(reply.contains("truncated file?"), "truncation at {end}: {reply}");
    }
    for (bytes, diagnostic) in [
        (with_mtp(1, &[1, 1, 2, 1], Dtype::F32, Dtype::F32, true), "invalid KV shapes"),
        (with_mtp(1, &kv, Dtype::F16, Dtype::F32, true), "KV dtype mismatch (F32 vs F16)"),
        (with_mtp(1, &kv, Dtype::F32, Dtype::F16, true), "invalid indexer idx_k [1, 1, 2] (F16)"),
        (with_mtp(0, &kv, Dtype::F32, Dtype::F32, true), "len 0 must not carry KV or indexer arrays"),
        (with_mtp(0, &kv, Dtype::F32, Dtype::F32, false), "len 0 must not carry KV or indexer arrays"),
    ] {
        let (code, reply) = restore(&bytes);
        assert_eq!(code, 400, "{diagnostic}: {reply}");
        assert!(reply.contains(diagnostic), "expected {diagnostic}, got {reply}");
    }
    assert_eq!(slot("save").0, 200);
    assert_eq!(std::fs::read(&file).unwrap(), trunk, "refusals altered the live slot");

    assert_eq!(slot("erase").0, 200);
    let (code, reply) = restore(&valid);
    assert_eq!(code, 200, "{reply}");
    assert_eq!(json::parse(&reply).unwrap().get("n_read").unwrap().as_u64(), Some(valid.len() as u64));
    assert_eq!(slot("save").0, 200);
    assert_eq!(std::fs::read(&file).unwrap(), trunk, "restore must retain trunk KV and drop MTP");
    handle.shutdown();
    server.join().unwrap();
}
