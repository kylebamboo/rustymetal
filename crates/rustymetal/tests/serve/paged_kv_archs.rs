//! End-to-end HTTP `rustymetal serve --paged-kv` integration tests for Slice 2a recurrent hybrid
//! architectures (`Qwen35Hybrid` and `Lfm2` / `Lfm2Moe`):
//! - `GET /props` `"paged_kv": true`, Exact GPU == CPU (`Exact` and `Flash`)
//! - Exact continuation prefix reuse vs partial divergent prefix safety (proving
//!   `SlotKv::has_recurrent_state()` prevents `TruncateStateless` from corrupting GDN / ShortConv)
//! - Fast GPU dense (`--attn flash`) and sealed `SealedTq4` + `PagedSpillRuntime` using compacted
//!   `pool.layers()` (not `model.config.num_layers`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use reference::gguf::GgufFormat;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Header, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::serve::spill_arena::KvSpillConfig;
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, AttnImpl, Device, Dtype, ExecMode};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::{Arc, Barrier, mpsc};
use std::time::Duration;

const V: usize = 264;

fn gpt2_byte_char(b: u8) -> char {
    if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
        b as char
    } else {
        let idx = (0..b)
            .filter(|&p| !((33..=126).contains(&p) || (161..=172).contains(&p) || p >= 174))
            .count() as u32;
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

fn build_qwen35_serve_model(dev: Device, exec_mode: ExecMode, attn_impl: AttnImpl) -> LlamaModel {
    let (d, h, hkv, hd, ff) = (48usize, 2usize, 1usize, 64usize, 64usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 8usize, 4usize);
    let conv_c = 2 * hk * dk + hv * dv;
    let kinds = [true, true, true, false, true, true, true, false];
    let kinds_json = format!(
        "[{}]",
        kinds
            .iter()
            .map(|&lin| if lin { "\"linear_attention\"" } else { "\"full_attention\"" })
            .collect::<Vec<_>>()
            .join(",")
    );
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","tie_word_embeddings":true,
        "text_config":{{"model_type":"qwen3_5_text","hidden_size":{d},"num_hidden_layers":8,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{ff},"vocab_size":{V},"rms_norm_eps":1e-6,
        "attn_output_gate":true,"full_attention_interval":4,"layer_types":{kinds_json},"linear_conv_kernel_dim":{kc},
        "linear_key_head_dim":{dk},"linear_num_key_heads":{hk},"linear_num_value_heads":{hv},"linear_value_head_dim":{dv},
        "tie_word_embeddings":true,"rope_parameters":{{"rope_type":"default","rope_theta":1000000.0,"partial_rotary_factor":0.5}}}}}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(0x5135_A2B1);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], lo: f32, hi: f32, dt: Dtype| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.uniform(lo, hi)).collect();
        let a = Array::from_slice(&vals, shape, dev).unwrap();
        arrays.insert(name, if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() });
    };
    let p = "model.language_model";
    put(format!("{p}.embed_tokens.weight"), &[V, d], -0.35, 0.35, Dtype::BF16);
    let s = 1.0 / (d as f32).sqrt();
    for (i, &lin) in kinds.iter().enumerate() {
        let l = format!("{p}.layers.{i}");
        if lin {
            let lp = format!("{l}.linear_attn");
            put(format!("{lp}.in_proj_qkv.weight"), &[conv_c, d], -s, s, Dtype::BF16);
            put(format!("{lp}.in_proj_z.weight"), &[hv * dv, d], -s, s, Dtype::BF16);
            put(format!("{lp}.in_proj_b.weight"), &[hv, d], -2.0 * s, 2.0 * s, Dtype::BF16);
            put(format!("{lp}.in_proj_a.weight"), &[hv, d], -4.0 * s, 4.0 * s, Dtype::BF16);
            put(format!("{lp}.conv1d.weight"), &[conv_c, 1, kc], -0.6, 0.6, Dtype::BF16);
            put(format!("{lp}.dt_bias"), &[hv], -0.8, 0.8, Dtype::BF16);
            put(format!("{lp}.A_log"), &[hv], -1.5, 1.5, Dtype::F32);
            put(format!("{lp}.norm.weight"), &[dv], 0.6, 1.4, Dtype::F32);
            put(format!("{lp}.out_proj.weight"), &[d, hv * dv], -0.25, 0.25, Dtype::BF16);
        } else {
            put(format!("{l}.self_attn.q_proj.weight"), &[h * hd * 2, d], -s, s, Dtype::BF16);
            put(format!("{l}.self_attn.k_proj.weight"), &[hkv * hd, d], -s, s, Dtype::BF16);
            put(format!("{l}.self_attn.v_proj.weight"), &[hkv * hd, d], -s, s, Dtype::BF16);
            put(format!("{l}.self_attn.o_proj.weight"), &[d, h * hd], -0.2, 0.2, Dtype::BF16);
            put(format!("{l}.self_attn.q_norm.weight"), &[hd], -0.2, 0.2, Dtype::BF16);
            put(format!("{l}.self_attn.k_norm.weight"), &[hd], -0.2, 0.2, Dtype::BF16);
        }
        put(format!("{l}.mlp.gate_proj.weight"), &[ff, d], -s, s, Dtype::BF16);
        put(format!("{l}.mlp.up_proj.weight"), &[ff, d], -s, s, Dtype::BF16);
        put(format!("{l}.mlp.down_proj.weight"), &[d, ff], -0.2, 0.2, Dtype::BF16);
        put(format!("{l}.input_layernorm.weight"), &[d], -0.2, 0.2, Dtype::BF16);
        put(format!("{l}.post_attention_layernorm.weight"), &[d], -0.2, 0.2, Dtype::BF16);
    }
    put(format!("{p}.norm.weight"), &[d], -0.2, 0.2, Dtype::BF16);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_parts(arrays, HashMap::new()), dev).unwrap();
    m.exec_mode = exec_mode;
    m.attn_impl = attn_impl;
    m
}

fn write_lfm2_moe_serve_gguf(path: &Path) {
    let (d, nh, nkv, hd, k, e, topk, ff, fe) = (64usize, 1, 1, 64, 3, 4, 2, 64, 32);
    let layers = "CCACA";
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("lfm2moe".into())),
        ("lfm2moe.block_count".into(), Value::U32(layers.len() as u32)),
        ("lfm2moe.context_length".into(), Value::U32(512)),
        ("lfm2moe.embedding_length".into(), Value::U32(d as u32)),
        ("lfm2moe.feed_forward_length".into(), Value::U32(ff as u32)),
        ("lfm2moe.attention.head_count".into(), Value::U32(nh as u32)),
        ("lfm2moe.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("lfm2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("lfm2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("lfm2moe.shortconv.l_cache".into(), Value::U32(k as u32)),
        ("lfm2moe.vocab_size".into(), Value::U32(V as u32)),
        ("lfm2moe.expert_count".into(), Value::U32(e as u32)),
        ("lfm2moe.expert_used_count".into(), Value::U32(topk as u32)),
        ("lfm2moe.expert_feed_forward_length".into(), Value::U32(fe as u32)),
        ("lfm2moe.leading_dense_block_count".into(), Value::U32(2)),
        ("lfm2moe.expert_gating_func".into(), Value::U32(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..V).map(|i| format!("t{i}")).collect()))),
    ];
    let mut r = Rng::new(0x1F32_9901);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let add = |r: &mut Rng, specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, shape: &[usize], scale: f32, bias: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| r.uniform(-scale, scale) + bias).collect();
        blobs.push(vals.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
    };
    add(&mut r, &mut specs, &mut blobs, "token_embd.weight".into(), &[V, d], 0.35, 0.0);
    add(&mut r, &mut specs, &mut blobs, "token_embd_norm.weight".into(), &[d], 0.1, 1.0);
    for (i, ch) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(&mut r, &mut specs, &mut blobs, p("attn_norm.weight"), &[d], 0.1, 1.0);
        add(&mut r, &mut specs, &mut blobs, p("ffn_norm.weight"), &[d], 0.1, 1.0);
        if ch == 'C' {
            add(&mut r, &mut specs, &mut blobs, p("shortconv.in_proj.weight"), &[3 * d, d], 0.25, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("shortconv.conv.weight"), &[d, k], 0.5, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("shortconv.out_proj.weight"), &[d, d], 0.2, 0.0);
        } else {
            add(&mut r, &mut specs, &mut blobs, p("attn_q.weight"), &[nh * hd, d], 0.25, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("attn_k.weight"), &[nkv * hd, d], 0.25, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("attn_v.weight"), &[nkv * hd, d], 0.25, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("attn_output.weight"), &[d, nh * hd], 0.2, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("attn_q_norm.weight"), &[hd], 0.1, 1.0);
            add(&mut r, &mut specs, &mut blobs, p("attn_k_norm.weight"), &[hd], 0.1, 1.0);
        }
        if i < 2 {
            add(&mut r, &mut specs, &mut blobs, p("ffn_gate.weight"), &[ff, d], 0.25, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("ffn_up.weight"), &[ff, d], 0.25, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("ffn_down.weight"), &[d, ff], 0.2, 0.0);
        } else {
            add(&mut r, &mut specs, &mut blobs, p("ffn_gate_inp.weight"), &[e, d], 0.4, 0.0);
            add(&mut r, &mut specs, &mut blobs, p("exp_probs_b.bias"), &[e], 0.2, 0.0);
            for (part, out, inp) in [("gate", fe, d), ("up", fe, d), ("down", d, fe)] {
                let vals: Vec<f32> = (0..e * out * inp).map(|_| r.uniform(-0.25, 0.25)).collect();
                blobs.push(reference::gguf_quant::quantize(GgufFormat::Q8_0, &vals, None).unwrap());
                specs.push(TensorSpec { name: p(&format!("ffn_{part}_exps.weight")), ty: GgmlType::Q8_0, dims: vec![inp, out, e] });
            }
        }
    }
    let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

struct ArchServer {
    handle: ShutdownHandle,
    jh: Option<std::thread::JoinHandle<()>>,
}

impl ArchServer {
    fn spawn<F: FnOnce() -> LlamaModel + Send + 'static>(make_model: F, cfg: ServeConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let jh = std::thread::spawn(move || {
            let tok = build_tokenizer();
            let model = make_model();
            let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
            res.unwrap();
        });
        Self { handle: rx.recv().unwrap(), jh: Some(jh) }
    }

    fn addr(&self) -> SocketAddr {
        self.handle.local_addr()
    }
}

impl Drop for ArchServer {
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

fn http_req_full(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String, String) {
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
    (code, head.to_string(), payload.to_string())
}

fn http_req(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let (code, _, payload) = http_req_full(addr, method, path, body);
    (code, payload)
}

fn complete_with_headers(
    addr: SocketAddr,
    prompt: &str,
    max_tokens: usize,
    cache_prompt: bool,
    ban_special: bool,
) -> (String, u64, u64, Vec<f64>, String) {
    let extra = if ban_special {
        r#","logprobs":1,"logit_bias":{"256":-100,"257":-100,"258":-100,"259":-100,"260":-100,"261":-100,"262":-100,"263":-100}"#
    } else {
        ""
    };
    let body = format!(
        r#"{{"prompt":"{prompt}","max_tokens":{max_tokens},"temperature":0,"cache_prompt":{cache_prompt}{extra}}}"#
    );
    let (code, head, payload) = http_req_full(addr, "POST", "/v1/completions", &body);
    assert_eq!(code, 200, "{payload}");
    let v = json::parse(&payload).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let text = choice.get("text").unwrap().as_str().unwrap().to_string();
    let lps = choice
        .get("logprobs")
        .and_then(|lp| lp.get("token_logprobs"))
        .and_then(|a| a.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect())
        .unwrap_or_default();
    let usage = v.get("usage").unwrap();
    let cached = usage
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .unwrap()
        .as_u64()
        .unwrap();
    let completion_tokens = usage.get("completion_tokens").unwrap().as_u64().unwrap();
    (text, cached, completion_tokens, lps, head)
}

fn complete(addr: SocketAddr, prompt: &str, max_tokens: usize, cache_prompt: bool) -> (String, u64) {
    let (text, cached, _, _, _) = complete_with_headers(addr, prompt, max_tokens, cache_prompt, false);
    (text, cached)
}

fn parse_metric(metrics: &str, name: &str) -> u64 {
    metrics
        .lines()
        .find_map(|l| l.strip_prefix(&format!("{name} ")))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0)
}

fn paged_cfg(
    slots: usize,
    quant: Option<KvQuant>,
    sparse_top_k: Option<usize>,
    spill_dir: Option<std::path::PathBuf>,
) -> ServeConfig {
    let mut cfg = ServeConfig {
        host: "127.0.0.1".into(),
        port: 0,
        slots,
        ctx_size: 512,
        prefill_chunk: 512,
        coop_prefill_chunk: Some(512),
        default_max_tokens: 6,
        metrics: true,
        alias: "paged-hybrid".into(),
        reasoning_split: false,
        paged_kv: true,
        kv_config: KvCacheConfig {
            quant,
            tq4_protect_boundaries: quant.is_some_and(|q| q.is_tq4()),
            dyadic_sparse: sparse_top_k.map(DyadicSparseConfig::new),
            ..KvCacheConfig::default()
        },
        ..ServeConfig::default()
    };
    if let Some(dir) = spill_dir {
        cfg.persist.kv_spill = KvSpillConfig {
            spill_dir: Some(dir),
            gpu_pages: Some(2),
            kappa: 2,
            deterministic: true,
            // Lossless TQ4 slab roundtrip so recalled continuation preserves exact parity with the no-spill control.
            transcode_v2b: false,
            explicit: true,
        };
    }
    cfg.spec.ngram = Some(false);
    cfg
}

/// Exercise real compacted `PagedSpillRuntime` eviction + recall on a hybrid recurrent server
/// (`> 2` sealed pages with `kv_gpu_pages = 2`):
/// 1. Dense `SealedTq4` + lossless spill (`transcode_v2b = false`, `sparse = None`): asserts
///    `outs_pre > 0`, continuation recall `ins_after > ins_before`, `kv_spill_bytes > 0`, slabs
///    created & cleaned up, AND bit-exact `cont_spill == cont_ctrl` + `cont_lps_spill == cont_lps_ctrl`
///    against the no-spill control (zero Lagrangian score bias).
/// 2. Sparse `SealedTq4 + dyadic_sparse(top_k = 2)` + lossless spill (`transcode_v2b = false`):
///    exercises GPU Lagrangian dual-LRU routing (`lambda = beta + pi >= 0.15`) on compacted
///    `pool.layers()`, asserting `outs_pre > 0`, continuation recall `ins_after > ins_before`,
///    `kv_spill_bytes > 0`, slabs created & cleaned up, and bit-exact deterministic replay across
///    two independent spill servers (Lagrangian routing intentionally penalizes cold pages by
///    `lambda` relative to a `lambda = 0` no-spill sparse server).
fn assert_compacted_spill_and_recall<F>(make_fast_model: F, tag: &str)
where
    F: Fn() -> LlamaModel + Send + Sync + 'static,
{
    let make = Arc::new(make_fast_model);
    // Byte-level tokenizer: 322 ASCII bytes -> 322 tokens -> 4 sealed pages (> gpu_pages=2, > top_k=2).
    let long_prompt = "alpha beta gamma delta ".repeat(14);
    let cont_prompt = format!("{long_prompt} verify");

    let run_spill = |sparse: Option<usize>, sub: &str| -> (String, Vec<f64>, String, Vec<f64>) {
        let spill_dir = crate::tmp_path::TmpPath::dir(&format!("paged-{tag}-{sub}-spill"), "slabs");
        let m_spill = Arc::clone(&make);
        let srv_spill = ArchServer::spawn(
            move || m_spill(),
            paged_cfg(1, Some(KvQuant::SealedTq4), sparse, Some(spill_dir.to_path_buf())),
        );
        let (pre_spill, c_pre_spill, n_pre_spill, pre_lps_spill, head_pre) =
            complete_with_headers(srv_spill.addr(), &long_prompt, 1, true, true);
        assert_eq!((c_pre_spill, n_pre_spill), (0, 1));
        assert!(
            head_pre.contains("X-RustyMetal-Kv-Spill: kv_spill;"),
            "{tag}/{sub}: prefill exceeding gpu_pages=2 must emit X-RustyMetal-Kv-Spill header:\n{head_pre}"
        );
        let (mc_pre, metrics_pre) = http_req(srv_spill.addr(), "GET", "/metrics", "");
        assert_eq!(mc_pre, 200, "{metrics_pre}");
        let outs_pre = parse_metric(&metrics_pre, "rustymetal:kv_spill_page_outs_total");
        let ins_before = parse_metric(&metrics_pre, "rustymetal:kv_spill_page_ins_total");
        assert!(outs_pre > 0, "{tag}/{sub}: expected kv_spill_page_outs_total > 0 after prefill:\n{metrics_pre}");

        let (cont_spill, c_cont_spill, n_cont_spill, cont_lps_spill, head_cont) =
            complete_with_headers(srv_spill.addr(), &cont_prompt, 6, true, true);
        assert_eq!(c_cont_spill, long_prompt.len() as u64, "{tag}/{sub}: spill server must reuse exact recurrent anchor");
        assert_eq!((n_cont_spill, cont_lps_spill.len()), (6, 6));
        assert!(cont_lps_spill.iter().all(|v| v.is_finite()), "{tag}/{sub}: non-finite continuation logprobs");
        assert!(
            head_cont.contains("X-RustyMetal-Kv-Spill: kv_spill;"),
            "{tag}/{sub}: continuation decode under spill must emit X-RustyMetal-Kv-Spill header:\n{head_cont}"
        );

        let (mc, metrics) = http_req(srv_spill.addr(), "GET", "/metrics", "");
        assert_eq!(mc, 200, "{metrics}");
        let outs = parse_metric(&metrics, "rustymetal:kv_spill_page_outs_total");
        let ins_after = parse_metric(&metrics, "rustymetal:kv_spill_page_ins_total");
        let bytes = parse_metric(&metrics, "rustymetal:kv_spill_bytes");
        assert!(outs >= outs_pre && outs > 0, "{tag}/{sub}: expected kv_spill_page_outs_total > 0:\n{metrics}");
        assert!(
            ins_after > ins_before,
            "{tag}/{sub}: expected recall during continuation (ins_before={ins_before}, ins_after={ins_after}):\n{metrics}"
        );
        assert!(bytes > 0, "{tag}/{sub}: expected real kv_spill_bytes > 0:\n{metrics}");
        let slabs_now: Vec<_> = std::fs::read_dir(&*spill_dir).unwrap().flatten().collect();
        assert!(!slabs_now.is_empty(), "{tag}/{sub}: expected on-disk slab files in spill_dir");

        drop(srv_spill);
        let slabs_after: Vec<_> = std::fs::read_dir(&*spill_dir).unwrap().flatten().collect();
        assert!(slabs_after.is_empty(), "{tag}/{sub}: expected 0 slab files after shutdown, found {slabs_after:?}");
        (pre_spill, pre_lps_spill, cont_spill, cont_lps_spill)
    };

    // 1. Dense lossless spill roundtrip vs no-spill dense SealedTq4 control: exact text + logprob parity.
    let m_ctrl = Arc::clone(&make);
    let srv_ctrl = ArchServer::spawn(move || m_ctrl(), paged_cfg(1, Some(KvQuant::SealedTq4), None, None));
    let (pre_ctrl, c_pre_ctrl, n_pre_ctrl, pre_lps_ctrl, _) =
        complete_with_headers(srv_ctrl.addr(), &long_prompt, 1, true, true);
    assert_eq!((c_pre_ctrl, n_pre_ctrl, pre_lps_ctrl.len()), (0, 1, 1));
    let (cont_ctrl, c_cont_ctrl, n_cont_ctrl, cont_lps_ctrl, _) =
        complete_with_headers(srv_ctrl.addr(), &cont_prompt, 6, true, true);
    assert_eq!(c_cont_ctrl, long_prompt.len() as u64, "{tag}: no-spill control must reuse exact recurrent anchor");
    assert_eq!((n_cont_ctrl, cont_lps_ctrl.len()), (6, 6));
    assert!(cont_lps_ctrl.iter().all(|v| v.is_finite()));
    drop(srv_ctrl);

    let (pre_dense, pre_lps_dense, cont_dense, cont_lps_dense) = run_spill(None, "dense");
    assert_eq!(pre_dense, pre_ctrl, "{tag}: dense spill prefill output must match no-spill control");
    assert_eq!(pre_lps_dense, pre_lps_ctrl, "{tag}: dense spill prefill logprob must match no-spill control");
    assert_eq!(cont_dense, cont_ctrl, "{tag}: dense post-recall continuation output must match no-spill control");
    assert_eq!(cont_lps_dense, cont_lps_ctrl, "{tag}: dense post-recall continuation logprobs must match no-spill control");

    // 2. Sparse Lagrangian dual-LRU spill (`dyadic_sparse(top_k = 2)`): verify real GPU-routed
    //    spill + continuation recall and bit-exact deterministic replay across independent runs.
    let (pre_sp1, pre_lps_sp1, cont_sp1, cont_lps_sp1) = run_spill(Some(2), "sparse1");
    let (pre_sp2, pre_lps_sp2, cont_sp2, cont_lps_sp2) = run_spill(Some(2), "sparse2");
    assert_eq!(pre_sp1, pre_sp2, "{tag}: sparse spill prefill replay must be deterministic");
    assert_eq!(pre_lps_sp1, pre_lps_sp2, "{tag}: sparse spill prefill logprob replay must be deterministic");
    assert_eq!(cont_sp1, cont_sp2, "{tag}: sparse post-recall continuation output must be deterministic");
    assert_eq!(cont_lps_sp1, cont_lps_sp2, "{tag}: sparse post-recall continuation logprobs must be deterministic");
}

/// End-to-end HTTP test for `Qwen35Hybrid` under `--paged-kv`:
/// 1. Exact (`AttnImpl::Exact` & `AttnImpl::Flash`) GPU == CPU with concurrent `B = 2` requests.
/// 2. Single-slot exact continuation reuses cached KV+GDN state (`cached > 0`) while a partial
///    divergent prefix NEVER emits `TruncateStateless` and matches a cold uncached run verbatim.
/// 3. Fast GPU dense (`--attn flash`) and sealed `SealedTq4` + `PagedSpillRuntime` (`pool.layers() == 2`).
#[test]
fn paged_kv_serve_qwen35_hybrid_exact_reuse_guard_and_fast_spill() {
    let p_base = "hybrid recurrent shared prefix alpha beta gamma";
    let p_div = "hybrid recurrent shared prefix delta epsilon zeta";
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let run_dev = |dev: Device| -> Vec<String> {
            let srv = ArchServer::spawn(move || build_qwen35_serve_model(dev, ExecMode::Exact, attn), paged_cfg(2, None, None, None));
            let (pc, props) = http_req(srv.addr(), "GET", "/props", "");
            assert_eq!(pc, 200, "{props}");
            assert_eq!(json::parse(&props).unwrap().get("paged_kv").unwrap().as_bool(), Some(true));

            let barrier = Arc::new(Barrier::new(2));
            let addr = srv.addr();
            let handles: Vec<_> = [p_base, p_div]
                .into_iter()
                .map(|p| {
                    let b = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        b.wait();
                        complete(addr, p, 6, true).0
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        };
        assert_eq!(run_dev(Device::Gpu), run_dev(Device::Cpu), "Qwen3.5 serve GPU != CPU ({attn:?})");
    }

    // Single-slot recurrent reuse safety: exact continuation reuses state; divergent partial
    // prefix must NOT truncate recurrent LinearState and must match a fresh cold run verbatim.
    let srv = ArchServer::spawn(
        || build_qwen35_serve_model(Device::Gpu, ExecMode::Exact, AttnImpl::Exact),
        paged_cfg(1, None, None, None),
    );
    let (_, c1) = complete(srv.addr(), p_base, 1, true);
    assert_eq!(c1, 0);
    let cont_prompt = format!("{p_base} follow up");
    let (out_cont, c_cont) = complete(srv.addr(), &cont_prompt, 6, true);
    assert!(c_cont > 0, "exact continuation on recurrent slot must reuse cached state");
    let (out_div_after_reuse, c_div) = complete(srv.addr(), p_div, 6, true);
    assert_eq!(c_div, 0, "partial divergent prefix on recurrent slot must not mid-truncate");
    let (out_div_cold, _) = complete(srv.addr(), p_div, 6, false);
    assert_eq!(out_div_after_reuse, out_div_cold, "divergent prefix after recurrent slot must match cold run");
    let (out_cont_cold, _) = complete(srv.addr(), &cont_prompt, 6, false);
    assert_eq!(out_cont, out_cont_cold, "exact continuation must match cold run");
    drop(srv);

    // Fast GPU dense + real compacted SealedTq4 spill/recall (`gpu_pages=2`, `dyadic_sparse top_k=2`).
    let srv_fast = ArchServer::spawn(
        || build_qwen35_serve_model(Device::Gpu, ExecMode::Fast, AttnImpl::Flash),
        paged_cfg(2, None, None, None),
    );
    let (out_a, _) = complete(srv_fast.addr(), p_base, 6, true);
    let (out_b, _) = complete(srv_fast.addr(), p_div, 6, true);
    assert!(!out_a.is_empty() && !out_b.is_empty());
    drop(srv_fast);
    assert_compacted_spill_and_recall(
        || build_qwen35_serve_model(Device::Gpu, ExecMode::Fast, AttnImpl::Flash),
        "qwen35",
    );
}

/// End-to-end HTTP test for `Lfm2Moe` under `--paged-kv`:
/// 1. Exact (`AttnImpl::Exact` & `AttnImpl::Flash`) GPU == CPU with concurrent `B = 2` requests.
/// 2. Single-slot exact continuation reuse vs partial divergent prefix safety (ShortConv intact).
/// 3. Fast GPU dense (`--attn flash`) and sealed `SealedTq4` + `PagedSpillRuntime` (`pool.layers() == 2`).
#[test]
fn paged_kv_serve_lfm2_moe_exact_reuse_guard_and_fast_spill() {
    let gguf = crate::tmp_path::TmpPath::new("paged-lfm2-serve", "lfm2moe.gguf");
    write_lfm2_moe_serve_gguf(&gguf);
    let p_base = "lfm2 shortconv shared prefix one two three";
    let p_div = "lfm2 shortconv shared prefix four five six";

    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let run_dev = |dev: Device| -> Vec<String> {
            let path = gguf.to_path_buf();
            let srv = ArchServer::spawn(
                move || {
                    let mut m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
                    m.exec_mode = ExecMode::Exact;
                    m.attn_impl = attn;
                    m
                },
                paged_cfg(2, None, None, None),
            );
            let (pc, props) = http_req(srv.addr(), "GET", "/props", "");
            assert_eq!(pc, 200, "{props}");
            assert_eq!(json::parse(&props).unwrap().get("paged_kv").unwrap().as_bool(), Some(true));

            let barrier = Arc::new(Barrier::new(2));
            let addr = srv.addr();
            let handles: Vec<_> = [p_base, p_div]
                .into_iter()
                .map(|p| {
                    let b = Arc::clone(&barrier);
                    std::thread::spawn(move || {
                        b.wait();
                        complete(addr, p, 6, true).0
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        };
        assert_eq!(run_dev(Device::Gpu), run_dev(Device::Cpu), "LFM2-MoE serve GPU != CPU ({attn:?})");
    }

    // Single-slot recurrent reuse safety on LFM2-MoE.
    let path1 = gguf.to_path_buf();
    let srv = ArchServer::spawn(
        move || {
            let mut m = Gguf::open(&path1, Device::Gpu).unwrap().load_model().unwrap();
            m.exec_mode = ExecMode::Exact;
            m.attn_impl = AttnImpl::Exact;
            m
        },
        paged_cfg(1, None, None, None),
    );
    let (_, c1) = complete(srv.addr(), p_base, 1, true);
    assert_eq!(c1, 0);
    let cont_prompt = format!("{p_base} next");
    let (out_cont, c_cont) = complete(srv.addr(), &cont_prompt, 6, true);
    assert!(c_cont > 0, "exact continuation on LFM2 recurrent slot must reuse cached state");
    let (out_div_after, c_div) = complete(srv.addr(), p_div, 6, true);
    assert_eq!(c_div, 0, "partial divergent prefix on LFM2 recurrent slot must not mid-truncate");
    let (out_div_cold, _) = complete(srv.addr(), p_div, 6, false);
    assert_eq!(out_div_after, out_div_cold, "LFM2 divergent prefix must match cold run");
    let (out_cont_cold, _) = complete(srv.addr(), &cont_prompt, 6, false);
    assert_eq!(out_cont, out_cont_cold, "LFM2 exact continuation must match cold run");
    drop(srv);

    // Fast GPU dense + real compacted SealedTq4 spill/recall (`gpu_pages=2`, `dyadic_sparse top_k=2`).
    let path_f = gguf.to_path_buf();
    let srv_fast = ArchServer::spawn(
        move || {
            let mut m = Gguf::open(&path_f, Device::Gpu).unwrap().load_model().unwrap();
            m.exec_mode = ExecMode::Fast;
            m.attn_impl = AttnImpl::Flash;
            m
        },
        paged_cfg(2, None, None, None),
    );
    let (out_a, _) = complete(srv_fast.addr(), p_base, 6, true);
    let (out_b, _) = complete(srv_fast.addr(), p_div, 6, true);
    assert!(!out_a.is_empty() && !out_b.is_empty());
    drop(srv_fast);
    let path_s = gguf.to_path_buf();
    assert_compacted_spill_and_recall(
        move || {
            let mut m = Gguf::open(&path_s, Device::Gpu).unwrap().load_model().unwrap();
            m.exec_mode = ExecMode::Fast;
            m.attn_impl = AttnImpl::Flash;
            m
        },
        "lfm2",
    );
}
