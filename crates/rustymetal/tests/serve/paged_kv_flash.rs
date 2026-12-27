//! End-to-end HTTP integration tests for `rustymetal serve --paged-kv --attn flash` across
//! Exact GPU/CPU (`Prim::FlashAttentionPaged`, `0-ULP` GPU == CPU) and Fast GPU (dense, legacy
//! `TqK8V4`, and sealed `SealedTq4` / `TqK4V2`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::gguf::{ArrayValue, Header, Value};
use rustymetal::json;
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, AttnImpl, Device, Dtype, ExecMode};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

const V: usize = 264;
const F: usize = 128;

fn gpt2_byte_char(b: u8) -> char {
    if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
        b as char
    } else {
        let idx = (0..b).filter(|&p| !((33..=126).contains(&p) || (161..=172).contains(&p) || p >= 174)).count() as u32;
        char::from_u32(256 + idx).unwrap()
    }
}

fn build_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| gpt2_byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

fn build_model(dev: Device, exec_mode: ExecMode, attn_impl: AttnImpl, head_dim: usize) -> LlamaModel {
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{head_dim},"num_hidden_layers":3,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":{head_dim},"intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = 0xF1A5_4A6E_D123_4567u64;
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
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::BF16).unwrap());
    };
    put("model.embed_tokens.weight".into(), &[V, head_dim], 0.35, 0.0);
    for i in 0..3 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[head_dim], 0.1, 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[head_dim, head_dim], 0.2, 0.0);
        put(format!("{p}.self_attn.k_proj.weight"), &[head_dim, head_dim], 0.2, 0.0);
        put(format!("{p}.self_attn.v_proj.weight"), &[head_dim, head_dim], 0.2, 0.0);
        put(format!("{p}.self_attn.o_proj.weight"), &[head_dim, head_dim], 0.2, 0.0);
        put(format!("{p}.self_attn.q_norm.weight"), &[head_dim], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[head_dim], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[head_dim], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[F, head_dim], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[F, head_dim], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[head_dim, F], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[head_dim], 0.1, 1.0);
    put("lm_head.weight".into(), &[V, head_dim], 0.25, 0.0);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap();
    m.exec_mode = exec_mode;
    m.attn_impl = attn_impl;
    m
}

struct FlashServer {
    handle: ShutdownHandle,
    jh: Option<std::thread::JoinHandle<()>>,
}

impl FlashServer {
    fn spawn(dev: Device, exec_mode: ExecMode, cfg: ServeConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let jh = std::thread::spawn(move || {
            let tok = build_tokenizer();
            let model = build_model(dev, exec_mode, AttnImpl::Flash, 64);
            let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
            res.unwrap();
        });
        Self { handle: rx.recv().unwrap(), jh: Some(jh) }
    }

    fn addr(&self) -> SocketAddr {
        self.handle.local_addr()
    }
}

impl Drop for FlashServer {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(jh) = self.jh.take() {
            let res = jh.join();
            if !std::thread::panicking() {
                res.unwrap();
            }
        }
    }
}

fn http_req(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

fn complete(addr: SocketAddr, prompt: &str, max_tokens: usize) -> (String, u64) {
    let body = format!(r#"{{"prompt":"{prompt}","max_tokens":{max_tokens},"temperature":0,"cache_prompt":true}}"#);
    let (code, payload) = http_req(addr, "POST", "/v1/completions", &body);
    assert_eq!(code, 200, "{payload}");
    let v = json::parse(&payload).unwrap();
    let text = v.get("choices").unwrap().as_array().unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    let cached = v
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .unwrap()
        .as_u64()
        .unwrap();
    (text, cached)
}

fn paged_cfg(slots: usize, quant: Option<KvQuant>) -> ServeConfig {
    let mut cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots,
        ctx_size: 512,
        prefill_chunk: 128,
        coop_prefill_chunk: Some(128),
        default_max_tokens: 8,
        alias: "paged-flash".into(),
        reasoning_split: false,
        paged_kv: true,
        kv_config: KvCacheConfig { quant, tq4_protect_boundaries: quant.is_some_and(|q| q.is_tq4()), ..KvCacheConfig::default() },
        ..ServeConfig::default()
    };
    cfg.spec.ngram = Some(false);
    cfg
}

#[test]
fn paged_kv_serve_exact_flash_gpu_matches_cpu_and_reuses_prefix() {
    let prompts = [
        "exact flash paged kv attention shared prefix prompt alpha",
        "exact flash paged kv attention shared prefix prompt beta",
    ];
    let run_dev = |dev: Device| -> Vec<String> {
        let srv = FlashServer::spawn(dev, ExecMode::Exact, paged_cfg(2, None));
        let (pc, props) = http_req(srv.addr(), "GET", "/props", "");
        assert_eq!(pc, 200, "{props}");
        let pj = json::parse(&props).unwrap();
        assert_eq!(pj.get("paged_kv").unwrap().as_bool(), Some(true), "{props}");
        assert_eq!(pj.get("exec_mode").unwrap().as_str(), Some("exact"), "{props}");

        let barrier = Arc::new(Barrier::new(prompts.len()));
        let addr = srv.addr();
        let handles: Vec<_> = prompts
            .iter()
            .map(|&p| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    complete(addr, p, 8).0
                })
            })
            .collect();
        let mut outs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let (follow, cached) = complete(addr, "exact flash paged kv attention shared prefix prompt alpha gamma", 8);
        assert!(cached > 0, "dev={dev:?}: expected prefix reuse hit, got cached={cached}");
        outs.push(follow);
        outs
    };
    let gpu_outs = run_dev(Device::Gpu);
    let cpu_outs = run_dev(Device::Cpu);
    assert_eq!(gpu_outs, cpu_outs, "Exact Flash paged serve GPU != CPU");
}

#[test]
fn paged_kv_serve_fast_flash_gpu_dense_tq4_and_sealed_repeatable() {
    let prompts = [
        "fast flash paged kv attention shared prefix one",
        "fast flash paged kv attention shared prefix two",
    ];
    for (quant, want_q) in [
        (None, "none"),
        (Some(KvQuant::SealedTq4), "tq4"),
        (Some(KvQuant::TqK4V2), "tq-k4v2"),
        (Some(KvQuant::TqK8V4), "tq-k8v4"),
    ] {
        let run_once = || -> Vec<String> {
            let srv = FlashServer::spawn(Device::Gpu, ExecMode::Fast, paged_cfg(2, quant));
            let (pc, props) = http_req(srv.addr(), "GET", "/props", "");
            assert_eq!(pc, 200, "{props}");
            let pj = json::parse(&props).unwrap();
            assert_eq!(pj.get("paged_kv").unwrap().as_bool(), Some(true), "{props}");
            assert_eq!(pj.get("exec_mode").unwrap().as_str(), Some("fast"), "{props}");
            assert_eq!(pj.get("kv_quant").unwrap().as_str(), Some(want_q), "{props}");

            let barrier = Arc::new(Barrier::new(prompts.len()));
            let addr = srv.addr();
            let handles: Vec<_> = prompts
                .iter()
                .map(|&p| {
                    let b = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        b.wait();
                        complete(addr, p, 8).0
                    })
                })
                .collect();
            let mut outs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            let (follow, cached) = complete(addr, "fast flash paged kv attention shared prefix one three", 8);
            assert!(cached > 0, "quant={want_q}: expected prefix reuse hit, got cached={cached}");
            outs.push(follow);
            outs
        };
        assert_eq!(run_once(), run_once(), "quant={want_q}: Fast Flash paged serve must be repeatable");
    }
}
