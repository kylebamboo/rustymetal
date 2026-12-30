//! End-to-end HTTP integration tests for `rustymetal serve --paged-kv` (Plan E Slice 2B).
//!
//! Covers:
//! - `0-ULP` exact bit-identical outputs vs contiguous `serve` (concurrent `B = 4` + multi-turn reuse)
//! - `KvQuant::Tq4` & `KvQuant::TqK8V4` Exact parity (legacy TQ4 preserved, not upgraded to sealed)
//! - 2-tier LRU reclamation (`PagedRadixCache` -> idle slot)
//! - 0 cross-LoRA `PagedRadixCache` hits
//! - `aux_lane` routed onto foreground paged slots (0 unbudgeted contiguous scratch)
//! - `POST /v1/rerank` HTTP `400`, prompt > cap HTTP `400`, overcommit HTTP `503` sibling isolation
//! - `POST /slots/{id}?action=erase` and `GET /props` `"paged_kv": bool`

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, Header, Value};
use rustymetal::json;
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::paged::PagedEngineState;
use rustymetal::serve::{LoraSpec, ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

const V: usize = 264;
const D: usize = 64;
const F: usize = 128;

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

pub(super) fn build_tokenizer() -> Tokenizer {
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

/// 3-layer uniform GQA model with `head_dim = 64` (layer 0 & 2 exercise Q8 boundary protection,
/// layer 1 exercises 4-bit TQ4/TqK8V4, and all 3 work for dense Exact).
pub(super) fn build_model(dev: Device) -> LlamaModel {
    let cfg_json = format!(
        r#"{{
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": {D},
            "num_hidden_layers": 3,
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
    let mut state = 0x5EED_9A6E_D123_4567u64;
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
    put("model.embed_tokens.weight".into(), &[V, D], 0.35, 0.0);
    for i in 0..3 {
        let p = format!("model.layers.{i}");
        put(format!("{p}.input_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.self_attn.q_proj.weight"), &[D, D], 0.2, 0.0);
        put(format!("{p}.self_attn.k_proj.weight"), &[D, D], 0.2, 0.0);
        put(format!("{p}.self_attn.v_proj.weight"), &[D, D], 0.2, 0.0);
        put(format!("{p}.self_attn.o_proj.weight"), &[D, D], 0.2, 0.0);
        put(format!("{p}.self_attn.q_norm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[D], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[F, D], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[F, D], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[D, F], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[D], 0.1, 1.0);
    let mut head_vals = vec![0.0f32; V * D];
    for r in 0..V {
        let boost = if (97..=122).contains(&r) { 0.8 } else { 0.05 };
        for c in 0..D {
            head_vals[r * D + c] =
                next_f32(boost, if (97..=122).contains(&r) { 0.15 } else { -0.4 });
        }
    }
    arrays.insert(
        "lm_head.weight".into(),
        Array::from_slice(&head_vals, &[V, D], dev).unwrap().try_astype(Dtype::BF16).unwrap(),
    );
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap();
    m.exec_mode = ExecMode::Exact;
    m
}

struct ServerGuard {
    handle: ShutdownHandle,
    jh: Option<std::thread::JoinHandle<()>>,
}

impl ServerGuard {
    fn spawn(dev: Device, cfg: ServeConfig) -> Self {
        Self::spawn_model(cfg, move || build_model(dev))
    }

    fn spawn_model(cfg: ServeConfig, model: impl FnOnce() -> LlamaModel + Send + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let jh = std::thread::spawn(move || {
            let tok = build_tokenizer();
            let model = model();
            let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
            res.unwrap();
        });
        let handle = rx.recv().unwrap();
        Self { handle, jh: Some(jh) }
    }

    fn addr(&self) -> SocketAddr {
        self.handle.local_addr()
    }
}

impl Drop for ServerGuard {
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

fn start_http(addr: SocketAddr, method: &str, path: &str, extra_headers: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    s
}

fn http_req(addr: SocketAddr, method: &str, path: &str, extra_headers: &str, body: &str) -> (u16, String) {
    let mut s = start_http(addr, method, path, extra_headers, body);
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

fn complete_raw(addr: SocketAddr, prompt: &str, max_tokens: usize) -> (u16, String) {
    let body = format!(
        r#"{{"prompt":"{prompt}","max_tokens":{max_tokens},"temperature":0,"cache_prompt":true}}"#
    );
    http_req(addr, "POST", "/v1/completions", "", &body)
}

fn completion_text_and_cached(payload: &str) -> (String, u64) {
    let v = json::parse(payload).unwrap();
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

fn base_cfg(slots: usize, ctx_size: usize, paged_kv: bool) -> ServeConfig {
    ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots,
        ctx_size,
        prefill_chunk: 128,
        coop_prefill_chunk: Some(128),
        default_max_tokens: 16,
        alias: "paged-test".into(),
        reasoning_split: false,
        paged_kv,
        kv_config: KvCacheConfig::default(),
        ..ServeConfig::default()
    }
}

#[test]
fn paged_kv_0ulp_vs_contiguous_and_props_and_erase_and_rerank() {
    let prompts = [
        "the quick brown fox jumps over the lazy dog alpha",
        "the quick brown fox jumps over the lazy dog beta gamma delta",
        "short prompt one",
        "another completely different prompt string for concurrent batching",
    ];
    let run_concurrent = |paged: bool| -> (Vec<String>, String) {
        let srv = ServerGuard::spawn(Device::Gpu, base_cfg(4, 512, paged));
        let (code, props) = http_req(srv.addr(), "GET", "/props", "", "");
        assert_eq!(code, 200, "{props}");
        let props_json = json::parse(&props).unwrap();
        assert_eq!(props_json.get("paged_kv").unwrap().as_bool(), Some(paged), "{props}");

        // 4 concurrent requests -> ragged B > 1 batching + piggyback prefill.
        let barrier = Arc::new(Barrier::new(prompts.len()));
        let addr = srv.addr();
        let handles: Vec<_> = prompts
            .iter()
            .map(|&p| {
                let b = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    b.wait();
                    let (code, body) = complete_raw(addr, p, 12);
                    assert_eq!(code, 200, "{body}");
                    completion_text_and_cached(&body).0
                })
            })
            .collect();
        let mut outputs: Vec<String> = handles.into_iter().map(|h| h.join().unwrap()).collect();

        // Multi-turn prefix reuse on shared prefix.
        let (code, body) = complete_raw(
            addr,
            "the quick brown fox jumps over the lazy dog alpha epsilon",
            12,
        );
        assert_eq!(code, 200, "{body}");
        let (follow_text, cached) = completion_text_and_cached(&body);
        assert!(cached > 0, "paged={paged}: expected prefix reuse hit, got cached={cached}");
        outputs.push(follow_text);

        if paged {
            // /v1/rerank must fail closed with HTTP 400 and pinned string.
            let (rc, rbody) = http_req(
                addr,
                "POST",
                "/v1/rerank",
                "",
                r#"{"query":"q","documents":["a","b"]}"#,
            );
            assert_eq!(rc, 400, "{rbody}");
            assert!(
                rbody.contains("paged_kv: /v1/rerank is not supported with --paged-kv"),
                "{rbody}"
            );

            // POST /slots/0?action=erase calls seq.release() and resets n_past to 0.
            let (ec, ebody) = http_req(addr, "POST", "/slots/0?action=erase", "", "");
            assert_eq!(ec, 200, "{ebody}");
            let ej = json::parse(&ebody).unwrap();
            assert!(ej.get("n_erased").unwrap().as_u64().unwrap() > 0, "{ebody}");
            let (sc, sbody) = http_req(addr, "GET", "/slots", "", "");
            assert_eq!(sc, 200, "{sbody}");
            let slots_arr = json::parse(&sbody).unwrap();
            let slot0 = &slots_arr.as_array().unwrap()[0];
            assert_eq!(slot0.get("n_past").unwrap().as_u64(), Some(0), "{sbody}");
        }
        (outputs, props)
    };

    let (contig_out, _) = run_concurrent(false);
    let (paged_out, _) = run_concurrent(true);
    assert_eq!(paged_out, contig_out, "paged serve must be 0-ULP identical to contiguous serve");
}

#[test]
fn paged_kv_tq4_exact_and_aux_lane_and_lora_isolation() {
    // 1. Legacy TQ4 & TqK8V4 Exact parity (not upgraded to SealedTq4) + GET /props reports "tq4".
    for (quant, want_label) in [(KvQuant::Tq4, "tq4"), (KvQuant::TqK8V4, "tq-k8v4")] {
        let prompt = "quantized paged kv exact parity verification across turns";
        let run = |dev: Device, paged: bool| -> String {
            let mut cfg = base_cfg(2, 512, paged);
            cfg.kv_config.quant = Some(quant);
            cfg.kv_config.tq4_protect_boundaries = true;
            cfg.spec.ngram = Some(false);
            let srv = ServerGuard::spawn(dev, cfg);
            let (pc, props) = http_req(srv.addr(), "GET", "/props", "", "");
            assert_eq!(pc, 200, "{props}");
            let pj = json::parse(&props).unwrap();
            assert_eq!(pj.get("kv_quant").unwrap().as_str(), Some(want_label), "{props}");
            assert_eq!(pj.get("paged_kv").unwrap().as_bool(), Some(paged), "{props}");
            let (c1, b1) = complete_raw(srv.addr(), prompt, 10);
            assert_eq!(c1, 200, "{b1}");
            let (t1, _) = completion_text_and_cached(&b1);
            let (c2, b2) = complete_raw(srv.addr(), &format!("{prompt} follow"), 10);
            assert_eq!(c2, 200, "{b2}");
            let (t2, cached) = completion_text_and_cached(&b2);
            assert!(cached > 0, "expected TQ4 prefix hit");
            format!("{t1}|{t2}")
        };
        let gpu_paged = run(Device::Gpu, true);
        let cpu_paged = run(Device::Cpu, true);
        assert_eq!(
            gpu_paged, cpu_paged,
            "{want_label}: GPU paged must match CPU paged at 0-ULP"
        );
        // Contiguous `serve` upgrades `Tq4` -> `SealedTq4` (BF16 live tail), while `TqK8V4` stays
        // legacy on both contiguous and paged `serve` — verify 0-ULP paged == contiguous for `TqK8V4`.
        if quant == KvQuant::TqK8V4 {
            let cpu_contig = run(Device::Cpu, false);
            assert_eq!(
                cpu_paged, cpu_contig,
                "{want_label}: CPU paged must match CPU legacy contiguous {want_label} at 0-ULP"
            );
        }
    }

    // 2. aux_lane runs on foreground paged slot (0 unbudgeted contiguous scratch) & releases slot.
    {
        let srv = ServerGuard::spawn(Device::Cpu, base_cfg(2, 512, true));
        let (code, body) = http_req(
            srv.addr(),
            "POST",
            "/v1/completions",
            "X-Rustymetal-Lane: aux\r\n",
            r#"{"prompt":"aux background task title","max_tokens":6,"temperature":0}"#,
        );
        assert_eq!(code, 200, "{body}");
        let (sc, sbody) = http_req(srv.addr(), "GET", "/slots", "", "");
        assert_eq!(sc, 200, "{sbody}");
        let arr = json::parse(&sbody).unwrap();
        assert_eq!(arr.as_array().unwrap().len(), 2, "must not grow scratch slots");
        for s in arr.as_array().unwrap() {
            assert_eq!(s.get("n_past").unwrap().as_u64(), Some(0), "aux slot must release blocks: {sbody}");
        }
    }

    // 3. Zero cross-LoRA PagedRadixCache hits.
    {
        let model_for_lora = build_model(Device::Cpu);
        let dir = TmpPath::dir("paged-kv-lora", "adapter");
        LoraAdapter::new(&model_for_lora, LoraConfig::default())
            .unwrap()
            .save(&dir)
            .unwrap();

        let mut cfg = base_cfg(2, 512, true);
        cfg.lora = vec![LoraSpec { path: dir.to_str().unwrap().into(), scale: 0.0 }];
        let srv = ServerGuard::spawn(Device::Cpu, cfg);
        let shared = "shared system prompt prefix that must never cross lora adapter boundaries";

        // Warm base-model radix entry.
        let (c1, b1) = http_req(
            srv.addr(),
            "POST",
            "/v1/completions",
            "",
            &format!(r#"{{"prompt":"{shared} one","max_tokens":8,"temperature":0,"cache_prompt":true}}"#),
        );
        assert_eq!(c1, 200, "{b1}");

        // Request with LoRA adapter id=0 active must get 0 cached tokens (zero cross-LoRA hit).
        let (c2, b2) = http_req(
            srv.addr(),
            "POST",
            "/v1/completions",
            "",
            &format!(
                r#"{{"prompt":"{shared} two","max_tokens":8,"temperature":0,"cache_prompt":true,"lora":[{{"id":0,"scale":1.0}}]}}"#
            ),
        );
        assert_eq!(c2, 200, "{b2}");
        let (_, cached_lora) = completion_text_and_cached(&b2);
        assert_eq!(cached_lora, 0, "cross-LoRA PagedRadixCache hit must be 0: {b2}");
    }
}

#[test]
fn paged_kv_2tier_lru_reclamation_prompt_cap_400_and_overcommit_503() {
    // Pool capped at 2 blocks (= 512 tokens total) across 2 slots (`ctx_size = 512`).
    let adapter = TmpPath::dir("paged-kv-pressure", "adapter");
    LoraAdapter::new(&build_model(Device::Cpu), LoraConfig::default())
        .unwrap()
        .save(&adapter)
        .unwrap();
    let mut cfg = base_cfg(2, 512, true);
    cfg.lora = vec![LoraSpec { path: adapter.to_str().unwrap().into(), scale: 0.0 }];
    PagedEngineState::set_test_block_cap(&mut cfg, 2);
    let srv = ServerGuard::spawn(Device::Cpu, cfg);
    let addr = srv.addr();

    // 1. Prompt requiring > 2 blocks (513 tokens -> 3 blocks > 2 cap) fails HTTP 400 verbatim.
    // Use ctx_size = 1024 on a separate check so ctx_size check doesn't fire first.
    {
        let mut cfg_cap = base_cfg(1, 1024, true);
        PagedEngineState::set_test_block_cap(&mut cfg_cap, 2);
        let srv_cap = ServerGuard::spawn(Device::Cpu, cfg_cap);
        let long_prompt = "a".repeat(520);
        let (code, body) = complete_raw(srv_cap.addr(), &long_prompt, 4);
        assert_eq!(code, 400, "{body}");
        assert!(
            body.contains("paged_kv: prompt requires 3 blocks, exceeding pool capacity (2 blocks)"),
            "unexpected prompt-cap error: {body}"
        );
    }

    // 2. 2-tier LRU reclamation: 3 sequential distinct prompts each take 1 full block (~250 toks);
    //    the 3rd prompt forces Tier-1 PagedRadixCache eviction + Tier-2 idle slot release and succeeds.
    for ch in ['a', 'b', 'c', 'd'] {
        let p = ch.to_string().repeat(240);
        let (code, body) = complete_raw(addr, &p, 4);
        assert_eq!(code, 200, "2-tier LRU reclaim failed on {ch}: {body}");
    }

    // 3. Overcommit HTTP 503 sibling isolation:
    //    2 concurrent requests each start with 252 tokens (1 block each = 2/2 blocks used) and
    //    generate 16 tokens -> crossing token 256 requires a 2nd block per slot (4 blocks > 2 cap).
    //    Exactly one slot must fail with HTTP 503 `PagedKvPool exhausted (...)` while the sibling
    //    completes HTTP 200 with intact output matching a single-slot reference run!
    let p0 = format!("x{}", "m".repeat(250));
    let p1 = format!("y{}", "n".repeat(250));
    let ref_out = |prompt: &str| -> String {
        let srv_ref = ServerGuard::spawn(Device::Cpu, base_cfg(1, 512, true));
        let (c, b) = complete_raw(srv_ref.addr(), prompt, 16);
        assert_eq!(c, 200, "{b}");
        completion_text_and_cached(&b).0
    };
    let want0 = ref_out(&p0);
    let want1 = ref_out(&p1);

    let barrier = Arc::new(Barrier::new(2));
    let (b0, b1) = (Arc::clone(&barrier), Arc::clone(&barrier));
    let (p0c, p1c) = (p0.clone(), p1.clone());
    let t0 = std::thread::spawn(move || {
        b0.wait();
        complete_raw(addr, &p0c, 16)
    });
    let t1 = std::thread::spawn(move || {
        b1.wait();
        complete_raw(addr, &p1c, 16)
    });
    let (r0, r1) = (t0.join().unwrap(), t1.join().unwrap());
    let statuses = [r0.0, r1.0];
    assert!(
        statuses.contains(&200) && statuses.contains(&503),
        "expected one 200 survivor and one 503 victim, got r0={r0:?} r1={r1:?}"
    );
    let (victim, survivor, survivor_want) = if r0.0 == 503 {
        (&r0.1, &r1.1, &want1)
    } else {
        (&r1.1, &r0.1, &want0)
    };
    assert!(
        victim.contains("PagedKvPool exhausted (need ") && victim.contains(" blocks, "),
        "unexpected 503 message: {victim}"
    );
    assert_eq!(
        completion_text_and_cached(survivor).0,
        *survivor_want,
        "surviving sibling output must be bit-exact after peer 503 abort"
    );

    // Each fresh prompt needs both blocks. Alternate foreground and aux after
    // the 503 to force repeated reclamation of radix and idle-slot owners.
    for (i, ch) in ['e', 'f', 'g', 'h', 'i', 'j'].into_iter().enumerate() {
        let prompt = ch.to_string().repeat(273);
        let want = ref_out(&prompt);
        let headers = if i % 2 == 0 { "" } else { "X-Rustymetal-Lane: aux\r\n" };
        let lora = if i % 2 == 0 { "[{\"id\":0,\"scale\":1.0}]" } else { "[]" };
        let payload = format!(
            r#"{{"prompt":"{prompt}","max_tokens":16,"temperature":0,"cache_prompt":true,"lora":{lora}}}"#
        );
        let (code, body) = http_req(addr, "POST", "/v1/completions", headers, &payload);
        assert_eq!(code, 200, "recovery round {i} failed to reclaim both blocks: {body}");
        assert_eq!(completion_text_and_cached(&body), (want, 0), "recovery round {i}");
    }
    for id in 0..2 {
        let (code, body) = http_req(addr, "POST", &format!("/slots/{id}?action=erase"), "", "");
        assert_eq!(code, 200, "{body}");
    }
    let (code, body) = http_req(addr, "GET", "/slots", "", "");
    assert_eq!(code, 200, "{body}");
    let slots = json::parse(&body).unwrap();
    let slots = slots.as_array().unwrap();
    assert_eq!(slots.len(), 2, "{body}");
    for slot in slots {
        assert_eq!(slot.get("n_past").and_then(json::Json::as_u64), Some(0), "{body}");
    }
}

#[test]
fn paged_kv_cow_forks_survive_peer_disconnect_and_busy_erase() {
    use rustymetal::serve::slot_store::{SlotOp, SlotOpKind};
    use rustymetal::serve::{
        ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle,
        serve_router_preloaded,
    };
    use std::io::{BufRead, BufReader};
    use std::sync::Mutex;
    use std::time::Instant;

    struct RouterGuard(RouterShutdownHandle);
    impl Drop for RouterGuard {
        fn drop(&mut self) {
            self.0.shutdown();
        }
    }

    let mut cfg = base_cfg(2, 512, true);
    cfg.prefill_chunk = 16;
    cfg.coop_prefill_chunk = Some(16);
    PagedEngineState::set_test_block_cap(&mut cfg, 4);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let server = std::thread::spawn(move || {
        let mut entry = ModelEntryConfig::from_serve("paged-test", None, cfg);
        entry.exec_mode = ExecMode::Exact;
        entry.device = Device::Cpu;
        let pre = PreloadedModel {
            cfg: entry,
            model: build_model(Device::Cpu),
            draft: None,
            tok: build_tokenizer(),
        };
        serve_router_preloaded(
            listener,
            RouterConfig::default(),
            vec![pre],
            vec![],
            Some(tx),
        )
        .unwrap()
        .1
        .unwrap();
    });
    let router = RouterGuard(rx.recv_timeout(Duration::from_secs(10)).unwrap());
    let addr = router.0.local_addr();
    let model = router.0.router().get_handle("paged-test").unwrap();
    let sched = model.loaded().unwrap().sched;
    let prefix = "p".repeat(193);
    let (code, body) = complete_raw(addr, &format!("{prefix}w"), 1);
    assert_eq!(code, 200, "{body}");
    for id in 0..2 {
        let (code, body) = http_req(addr, "POST", &format!("/slots/{id}?action=erase"), "", "");
        assert_eq!(code, 200, "{body}");
    }
    assert!(sched.slot_snapshots().iter().all(|s| s.n_past == 0));

    // Pause after the first request has appended to the radix fork's partial block,
    // and again after the sibling has done the same while both are prefilling.
    let prefix_len = prefix.len();
    let (paused_tx, paused) = mpsc::channel();
    let (resume, resume_rx) = mpsc::channel();
    let phase = Mutex::new((0, resume_rx));
    let hook_sched = Arc::clone(&sched);
    router.0.router().set_step_hook(Arc::new(move |_| {
        let mut phase = phase.lock().unwrap();
        let active: Vec<_> = hook_sched
            .slot_snapshots()
            .into_iter()
            .filter(|s| s.is_processing && s.n_past > prefix_len && s.n_decoded == 0)
            .collect();
        if phase.0 < 2 && active.len() == phase.0 + 1 {
            phase.0 += 1;
            if paused_tx.send(active).is_ok() {
                let _ = phase.1.recv_timeout(Duration::from_secs(15));
            }
        }
    }));

    let victim = format!("{prefix}{}", "v".repeat(260));
    let sibling = format!("{prefix}{}", "s".repeat(230));
    let mut sse = BufReader::new(start_http(
        addr,
        "POST",
        "/v1/completions",
        "",
        &format!(
            r#"{{"prompt":"{victim}","max_tokens":8,"temperature":0,"cache_prompt":true,"stream":true}}"#
        ),
    ));
    let mut headers = String::new();
    loop {
        let mut line = String::new();
        assert_ne!(sse.read_line(&mut line).unwrap(), 0, "{headers}");
        if line == "\r\n" {
            break;
        }
        headers.push_str(&line);
    }
    assert!(headers.starts_with("HTTP/1.1 200"), "{headers}");
    assert!(
        headers.to_ascii_lowercase().contains("text/event-stream"),
        "{headers}"
    );
    let mid_prefill = paused.recv_timeout(Duration::from_secs(10)).unwrap();
    let victim_id = mid_prefill[0].id;
    assert!(mid_prefill[0].n_past < victim.len());

    let wait_queued = || {
        let deadline = Instant::now() + Duration::from_secs(8);
        while model.metrics_snapshot().2.queue_depth != 1 {
            assert!(Instant::now() < deadline, "request never queued");
            std::thread::sleep(Duration::from_millis(1));
        }
    };

    let (erase_tx, erase) = mpsc::channel();
    sched
        .enqueue_slot_op(SlotOp {
            id: victim_id,
            kind: SlotOpKind::Erase,
            tx: erase_tx,
        })
        .unwrap();
    let other = sibling.clone();
    let surviving = std::thread::spawn(move || complete_raw(addr, &other, 8));
    wait_queued();
    resume.send(()).unwrap();
    let (code, message) = erase
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .unwrap_err();
    assert_eq!(code, 409, "{message}");
    let both = paused.recv_timeout(Duration::from_secs(10)).unwrap();
    assert!(
        both.iter()
            .any(|s| s.id == victim_id && s.n_past < victim.len())
    );
    assert!(
        both.iter()
            .any(|s| s.id != victim_id && s.n_past < sibling.len())
    );
    let aux_prompt = format!("{prefix}aux");
    let aux_body = format!(
        r#"{{"prompt":"{aux_prompt}","max_tokens":8,"temperature":0,"cache_prompt":true}}"#
    );
    let aux = std::thread::spawn(move || {
        http_req(
            addr,
            "POST",
            "/v1/completions",
            "X-Rustymetal-Lane: aux\r\n",
            &aux_body,
        )
    });
    wait_queued();
    assert_eq!(
        sched
            .slot_snapshots()
            .iter()
            .filter(|s| s.is_processing)
            .count(),
        2
    );
    sse.get_ref().shutdown(std::net::Shutdown::Both).unwrap();
    drop(sse);
    resume.send(()).unwrap();

    let (code, body) = surviving.join().unwrap();
    assert_eq!(code, 200, "{body}");
    let (from_fork, cached) = completion_text_and_cached(&body);
    assert_eq!(cached, prefix_len as u64, "{body}");
    let (code, body) = aux.join().unwrap();
    assert_eq!(code, 200, "{body}");
    let (aux_text, aux_cached) = completion_text_and_cached(&body);
    assert_eq!(aux_cached, 0, "aux request must start cold: {body}");
    let metrics = model.metrics_snapshot().2;
    assert_eq!(
        metrics.requests_completed, 3,
        "disconnected request completed: {metrics:?}"
    );
    let drained = sched.slot_snapshots();
    assert!(!drained[victim_id].is_processing, "{drained:?}");
    assert_eq!(drained[victim_id].n_decoded, 0, "{drained:?}");
    let (code, body) = http_req(
        addr,
        "POST",
        &format!("/slots/{victim_id}?action=erase"),
        "",
        "",
    );
    assert_eq!(code, 200, "{body}");
    assert_eq!(sched.slot_snapshots()[victim_id].n_past, 0);
    drop(router);
    server.join().unwrap();

    let fresh = ServerGuard::spawn(Device::Cpu, base_cfg(1, 512, false));
    let (code, body) = complete_raw(fresh.addr(), &sibling, 8);
    assert_eq!(code, 200, "{body}");
    assert_eq!(from_fork, completion_text_and_cached(&body).0);
    let (code, body) = complete_raw(fresh.addr(), &aux_prompt, 8);
    assert_eq!(code, 200, "{body}");
    assert_eq!(aux_text, completion_text_and_cached(&body).0);
}

#[test]
fn paged_kv_pool_recovers_every_block_after_fork_drain() -> rustymetal::Result<()> {
    use rustymetal::kvcache::{KV_BLOCK_SIZE, PagedKvPool};

    let model = build_model(Device::Cpu);
    let cap = 4;
    let mut pool = PagedKvPool::for_model(&model, cap, KV_BLOCK_SIZE, &KvCacheConfig::default())?;
    for i in 0..6 {
        let prompt = vec![i + 64; KV_BLOCK_SIZE - 2];
        let mut root = pool.new_seq();
        model.forward_batch_tokens_paged(&mut pool, &mut [&mut root], &[&prompt], &[false])?;
        let mut cancelled = root.fork()?;
        let mut survivor = root.fork()?;
        let append = [i + 97; 3];
        model.forward_batch_tokens_paged(
            &mut pool,
            &mut [&mut cancelled, &mut survivor],
            &[&append[..1], &append],
            &[false, false],
        )?;
        assert_eq!(
            pool.num_free(),
            0,
            "root, two CoW copies and one tail fill the pool"
        );
        assert_ne!(cancelled.blocks()[0], survivor.blocks()[0]);
        cancelled.release()?;
        assert_eq!(pool.num_free(), 1);
        drop(root);
        assert_eq!(pool.num_free(), 2);
        assert_eq!(survivor.len(), KV_BLOCK_SIZE + 1);
        survivor.release()?;
        assert_eq!(
            pool.num_free(),
            pool.num_blocks(),
            "round {i} leaked blocks"
        );
    }
    Ok(())
}

#[path = "lora_route_boundaries.rs"]
mod lora_route_boundaries;
