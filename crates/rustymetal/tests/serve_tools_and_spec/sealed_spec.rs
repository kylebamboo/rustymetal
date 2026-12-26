//! End-to-end `rustymetal serve` regression tests for speculative decoding on sealed KV caches
//! (`SealedTq4`, `TqK4V2`, `TqK3V2`) right below a `64`-token seal boundary (`tail_len = 55`).
//!
//! Covers:
//! - Single-slot default-on `--spec-ngram` (`serve/spec_sidecar.rs`) and `draft_len > 15` cap
//! - Batched `B > 1` `--spec-ngram` (`serve/batch_step.rs`) and `draft_len > 15` cap
//! - Exact token/content parity vs unspeculated (`--no-spec-ngram`) baseline with zero HTTP 500

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::json;
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::{ServeConfig, ShutdownHandle, SpecConfig, serve_with_listener_spec};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Barrier, mpsc};

const V: usize = 264;
const D: usize = 64;
const F: usize = 128;

fn build_sealed_tiny_model(dev: Device, seed: u64) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": {D},
            "intermediate_size": {F},
            "vocab_size": {V},
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": false,
            "rope_theta": 10000.0
        }}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = seed;
    let mut next_f32 = |scale: f32, center: f32| -> f32 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        center + (2.0 * u - 1.0) * scale
    };
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| next_f32(scale, center)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap();
        arrays.insert(name, a);
    };
    put("model.embed_tokens.weight".into(), &[V, D], 0.4, 0.0);
    let p = "model.layers.0";
    put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
    put(format!("{p}.self_attn.q_proj.weight"), &[D, D], 0.25, 0.0);
    put(format!("{p}.self_attn.k_proj.weight"), &[D, D], 0.25, 0.0);
    put(format!("{p}.self_attn.v_proj.weight"), &[D, D], 0.25, 0.0);
    put(format!("{p}.self_attn.o_proj.weight"), &[D, D], 0.25, 0.0);
    put(format!("{p}.self_attn.q_norm.weight"), &[D], 0.1, 1.0);
    put(format!("{p}.self_attn.k_norm.weight"), &[D], 0.1, 1.0);
    put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
    put(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.25, 0.0);
    put(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.25, 0.0);
    put(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.25, 0.0);
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    let mut head_vals = vec![0.0f32; V * D];
    for r in 97..=122 {
        for c in 0..D {
            head_vals[r * D + c] = next_f32(0.8, 0.15);
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], dev).unwrap().try_astype(Dtype::BF16).unwrap(),
    );
    let mut model = LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap();
    model.exec_mode = ExecMode::Exact;
    model
}

fn spawn_sealed(
    slots: usize,
    quant: KvQuant,
    spec: SpecConfig,
) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        port: 0,
        slots,
        ctx_size: 1024,
        prefill_chunk: 256,
        coop_prefill_chunk: Some(256),
        default_max_tokens: 24,
        alias: "sealed-spec-test".into(),
        reasoning_split: false,
        kv_config: KvCacheConfig {
            quant: Some(quant),
            ..Default::default()
        },
        spec,
        ..ServeConfig::default()
    };
    let jh = std::thread::spawn(move || {
        let tok = super::spec::build_chatml_tokenizer();
        let model = build_sealed_tiny_model(Device::Cpu, 0x5EA1_ED00_CAFE_1234);
        let _ = serve_with_listener_spec(listener, &model, None, &tok, cfg, Some(tx)).unwrap();
    });
    (rx.recv().unwrap(), jh)
}

/// Build a user message whose ChatML-encoded prompt has exact `logical_tail_len == target_tail`
/// (i.e. `(prompt_tokens - 16) % 64 == target_tail`) AND embeds `\n<ch><16 continuation chars>`
/// for every `a..=z`, guaranteeing a 16-token n-gram proposal (capped to 15) on the very first
/// decode step regardless of which lowercase token the model samples first.
fn build_boundary_prompt(tok: &Tokenizer, target_tail: usize, fill_char: char) -> String {
    let mut body = String::new();
    for b in b'a'..=b'z' {
        body.push('\n');
        body.push(b as char);
        for k in 0..16u8 {
            body.push((b'a' + ((b - b'a' + k + 1) % 26)) as char);
        }
    }
    let chat_len = |content: &str| {
        let rendered = format!(
            "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n"
        );
        tok.encode(&rendered, false).unwrap().len()
    };
    let mut n = chat_len(&body);
    let cur_tail = (n - 16) % 64;
    let pad = (target_tail + 64 - cur_tail) % 64;
    for _ in 0..pad {
        body.push(fill_char);
    }
    n = chat_len(&body);
    assert_eq!((n - 16) % 64, target_tail, "prompt_len={n} tail mismatch");
    body
}

fn post_chat(addr: SocketAddr, prompt: &str, max_tokens: usize, seed: u64) -> (String, String, u64) {
    let escaped = prompt.replace('\n', "\\n");
    let body = format!(
        r#"{{"model":"sealed-spec-test","messages":[{{"role":"user","content":"{escaped}"}}],"max_tokens":{max_tokens},"temperature":0.0,"seed":{seed},"stream":false,"cache_prompt":false}}"#
    );
    let mut s = TcpStream::connect(addr).unwrap();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    assert_eq!(code, 200, "unexpected HTTP {code}: {payload}");
    let v = json::parse(payload).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let content = choice.get("message").unwrap().get("content").unwrap().as_str().unwrap().to_string();
    let finish = choice.get("finish_reason").unwrap().as_str().unwrap().to_string();
    let n_comp = v.get("usage").unwrap().get("completion_tokens").unwrap().as_u64().unwrap();
    (content, finish, n_comp)
}

#[test]
fn serve_single_slot_sealed_ngram_boundary_and_draft_cap_matches_plain() {
    let tok = super::spec::build_chatml_tokenizer();
    let prompt_55 = build_boundary_prompt(&tok, 55, 'q');
    let plain_spec = SpecConfig {
        ngram: Some(false),
        ..SpecConfig::default()
    };
    let ngram_spec = SpecConfig {
        ngram: None, // default-on single-slot n-gram
        ngram_draft_max: 16, // > 15: verifies sealed cap prevents ERR_SEALED_VERIFY
        ..SpecConfig::default()
    };

    for quant in [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2] {
        let (base_h, base_j) = spawn_sealed(1, quant, plain_spec);
        let expected = post_chat(base_h.local_addr(), &prompt_55, 24, 42);
        base_h.shutdown();
        base_j.join().unwrap();

        let (spec_h, spec_j) = spawn_sealed(1, quant, ngram_spec);
        let got = post_chat(spec_h.local_addr(), &prompt_55, 24, 42);
        let counters = spec_h.spec_counters();
        spec_h.shutdown();
        spec_j.join().unwrap();

        assert_eq!(got, expected, "single-slot sealed {quant:?} parity mismatch");
        assert!(
            counters.ngram.steps > 0
                && counters.ngram.drafted >= 15
                && counters.ngram.accepted < counters.ngram.drafted,
            "expected active n-gram drafting + rejection across seal boundary on {quant:?}, got {counters:?}"
        );
    }
}

#[test]
fn serve_batched_sealed_ngram_boundary_and_draft_cap_matches_plain() {
    let tok = super::spec::build_chatml_tokenizer();
    let prompts = [
        build_boundary_prompt(&tok, 55, 'q'),
        build_boundary_prompt(&tok, 58, 'w'),
    ];
    let plain_spec = SpecConfig {
        ngram: Some(false),
        ..SpecConfig::default()
    };
    let batched_ngram = SpecConfig {
        ngram: Some(true),
        ngram_draft_max: 16, // > 15: verifies batch_step cap prevents ERR_SEALED_VERIFY
        ..SpecConfig::default()
    };

    for quant in [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2] {
        let (base_h, base_j) = spawn_sealed(1, quant, plain_spec);
        let expected: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| post_chat(base_h.local_addr(), p, 24, 100 + i as u64))
            .collect();
        base_h.shutdown();
        base_j.join().unwrap();

        let (batch_h, batch_j) = spawn_sealed(2, quant, batched_ngram);
        let addr = batch_h.local_addr();
        let barrier = Arc::new(Barrier::new(2));
        let hs: Vec<_> = prompts
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, p)| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    post_chat(addr, &p, 24, 100 + i as u64)
                })
            })
            .collect();
        let got: Vec<_> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        let counters = batch_h.spec_counters();
        batch_h.shutdown();
        batch_j.join().unwrap();

        assert_eq!(got, expected, "batched sealed {quant:?} parity mismatch");
        assert!(
            counters.ngram.steps > 0
                && counters.ngram.drafted >= 15
                && counters.ngram.accepted < counters.ngram.drafted,
            "expected active batched n-gram drafting + rejection across seal boundary on {quant:?}, got {counters:?}"
        );
    }
}
