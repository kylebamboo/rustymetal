//! End-to-end HTTP integration tests for `rustymetal serve --paged-kv` under `ExecMode::Fast`
//! on GPU (Plan E Slice 3): dense and `--kv-quant tq4` / `tq-k8v4`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rustymetal::gguf::{ArrayValue, Header, Value};
use rustymetal::json;
use rustymetal::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant, PagedKvPool};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode};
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

fn build_fast_model(dev: Device, head_dim: usize) -> LlamaModel {
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{head_dim},"num_hidden_layers":3,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":{head_dim},"intermediate_size":{F},"vocab_size":{V},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut state = 0xFA57_9A6E_D123_4567u64;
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
    m.exec_mode = ExecMode::Fast;
    m
}

struct FastServer {
    handle: ShutdownHandle,
    jh: Option<std::thread::JoinHandle<()>>,
}

impl FastServer {
    fn spawn(cfg: ServeConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let jh = std::thread::spawn(move || {
            let tok = build_tokenizer();
            let model = build_fast_model(Device::Gpu, 64);
            let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
            res.unwrap();
        });
        Self { handle: rx.recv().unwrap(), jh: Some(jh) }
    }

    fn addr(&self) -> SocketAddr {
        self.handle.local_addr()
    }
}

impl Drop for FastServer {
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

#[test]
fn paged_kv_serve_fast_gpu_dense_and_tq4_concurrent_and_repeatable() {
    let prompts = [
        "fast tier paged kv attention test prompt number one with shared prefix alpha",
        "fast tier paged kv attention test prompt number one with shared prefix beta",
        "short fast prompt",
        "fourth concurrent prompt exercising ragged fast prefill and decode on gpu",
    ];
    for (quant, want_q) in [(None, "none"), (Some(KvQuant::Tq4), "tq4"), (Some(KvQuant::TqK8V4), "tq-k8v4")] {
        let run_once = || -> Vec<String> {
            let mut cfg = ServeConfig {
                host: "127.0.0.1".into(),
                port: 0,
                slots: 4,
                ctx_size: 512,
                prefill_chunk: 128,
                coop_prefill_chunk: Some(128),
                default_max_tokens: 12,
                alias: "paged-fast".into(),
                reasoning_split: false,
                paged_kv: true,
                kv_config: KvCacheConfig { quant, tq4_protect_boundaries: true, ..KvCacheConfig::default() },
                ..ServeConfig::default()
            };
            cfg.spec.ngram = Some(false);
            let srv = FastServer::spawn(cfg);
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
                        complete(addr, p, 10).0
                    })
                })
                .collect();
            let mut outs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();

            let (follow, cached) = complete(
                addr,
                "fast tier paged kv attention test prompt number one with shared prefix alpha gamma",
                10,
            );
            assert!(cached > 0, "quant={want_q}: expected prefix reuse hit, got cached={cached}");
            outs.push(follow);
            outs
        };
        let a = run_once();
        let b = run_once();
        assert_eq!(a, b, "quant={want_q}: Fast paged serve must be repeatable (T0)");
    }
}

#[test]
fn paged_kv_serve_fast_gpu_sparse_four_slots_replay_forked_8k_prefix() {
    let mut cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots: 4,
        ctx_size: 8448,
        prefill_chunk: 512,
        coop_prefill_chunk: Some(512),
        default_max_tokens: 4,
        alias: "paged-sparse".into(),
        reasoning_split: false,
        paged_kv: true,
        kv_config: KvCacheConfig { quant: Some(KvQuant::Tq4), dyadic_sparse: Some(DyadicSparseConfig::new(32)),
            ..KvCacheConfig::default() },
        ..ServeConfig::default()
    };
    cfg.spec.ngram = Some(false);
    let srv = FastServer::spawn(cfg);
    let prefix = "a".repeat(8192);
    let _ = complete(srv.addr(), &format!("{prefix}{}", "X".repeat(81)), 4);
    let prompts = ["B", "M", "Q", "Z"].map(|suffix| format!("{prefix}{suffix}"));
    let barrier = Arc::new(Barrier::new(prompts.len()));
    let addr = srv.addr();
    let concurrent: Vec<_> = prompts.iter().cloned().map(|prompt| {
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait();
            complete(addr, &prompt, 4)
        })
    }).collect();
    for (prompt, worker) in prompts.iter().zip(concurrent) {
        let (text, reused) = worker.join().unwrap();
        assert!(reused >= 8144, "expected a sealed 8K prefix hit, got {reused}");
        let (serial, _) = complete(addr, prompt, 4);
        assert_eq!(text, serial, "concurrent fork differs from serial replay");
    }
}

#[test]
fn paged_sparse_four_slot_batch_preserves_8k_forks_and_releases_pool() {
    let model = build_fast_model(Device::Gpu, 64);
    let cfg = KvCacheConfig {
        quant: Some(KvQuant::SealedTq4),
        dyadic_sparse: Some(DyadicSparseConfig::new(32)),
        ..Default::default()
    };
    let mut pool = PagedKvPool::for_model(&model, 144, 64, &cfg).unwrap();
    pool.eval().unwrap();
    let base_bytes = pool.bucketed_bytes();
    let mut source = pool.new_seq();
    let prefix = [12u32; 8192];
    for chunk in prefix.chunks(512) {
        model.forward_batch_tokens_paged(&mut pool, &mut [&mut source], &[chunk], &[false]).unwrap();
    }
    let baseline_free = pool.num_free();
    let raw_bytes = pool.owned_bytes();
    assert!(raw_bytes > 0);
    let mut run = |tokens: [u32; 4]| {
        let mut forks = [(); 4].map(|()| source.fork().unwrap());
        assert_eq!(pool.owned_bytes(), raw_bytes);
        let mut refs = forks.iter_mut().collect::<Vec<_>>();
        let input = tokens.each_ref().map(std::slice::from_ref);
        let first = model.forward_batch_tokens_paged(&mut pool, &mut refs, &input, &[false; 4]).unwrap();
        let second = model.forward_batch_tokens_paged(&mut pool, &mut refs, &input, &[false; 4]).unwrap();
        drop(refs);
        for fork in &forks {
            let tail = fork.blocks().len() - 1;
            assert_eq!(fork.blocks()[..tail], source.blocks()[..tail]);
            assert_ne!(fork.blocks()[tail], source.blocks()[tail]);
        }
        assert_eq!(pool.num_free(), baseline_free - 4);
        assert_eq!(pool.bucketed_bytes(), base_bytes + pool.owned_bytes());
        drop(forks);
        assert_eq!(pool.num_free(), baseline_free);
        assert_eq!(pool.owned_bytes(), raw_bytes);
        first.iter().zip(&second).map(|(a, b)| (a.to_bits().unwrap(), b.to_bits().unwrap())).collect::<Vec<_>>()
    };
    let forward = run([14, 16, 18, 20]);
    let reverse = run([20, 18, 16, 14]);
    assert_eq!(forward, reverse.into_iter().rev().collect::<Vec<_>>());
    source.release().unwrap();
    assert_eq!(pool.owned_bytes(), 0);
    assert_eq!(pool.num_free(), pool.num_blocks());
    assert_eq!(pool.bucketed_bytes(), base_bytes);
}


#[test]
fn paged_kv_fast_forward_d80_dense_and_sparse() {
    let model = build_fast_model(Device::Gpu, 80);
    let tokens = [1; 16 + 64 * 2 + 1];
    let mut boundary = None;
    for dyadic_sparse in [None, Some(DyadicSparseConfig::new(1))] {
        let kv = KvCacheConfig { quant: Some(KvQuant::SealedTq4), dyadic_sparse, ..Default::default() };
        let mut pool = PagedKvPool::for_model(&model, 8, 64, &kv).unwrap();
        let mut seq = pool.new_seq();
        for (step, chunk) in [&tokens[..tokens.len() - 2], &tokens[tokens.len() - 2..tokens.len() - 1], &tokens[tokens.len() - 1..]].into_iter().enumerate() {
            let logits = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[chunk], &[false]).unwrap();
            let values = logits[0].to_vec().unwrap();
            assert_eq!(values.len(), V);
            assert!(values.iter().all(|x| x.is_finite()));
            if step == 1 {
                if let Some(dense) = &boundary {
                    assert_eq!(dense, &values, "the seal-boundary step uses dense attention");
                } else {
                    boundary = Some(values);
                }
            }
        }
        assert_eq!(seq.len(), tokens.len());
        drop(seq);
        assert_eq!(pool.owned_bytes(), 0);
        assert_eq!(pool.num_free(), pool.num_blocks());
    }
}
