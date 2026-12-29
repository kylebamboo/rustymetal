//! End-to-end HTTP `rustymetal serve --paged-kv` integration tests for Slice 2b non-PLE,
//! non-KV-sharing `Gemma4` (`26B-A4B` / `31B` style):
//! - `GET /props` reports `"paged_kv": true`
//! - Exact GPU == Exact CPU == contiguous serve parity on `/v1/completions` (`Exact` & `Flash`)
//! - Exact continuation reuse, cross-slot exact-anchor radix sharing, and SWA rewind-past-ring
//!   clean `Fresh` reset (`cached_tokens == 0`, exact output & logprob parity vs fresh server)
//! - Fast GPU `--paged-kv --attn flash` concurrent 2-slot decode repeatability.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Header, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant, paged_swa_ring_rows};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, Error, ExecMode};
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
    for sp in ["<pad>", "<eos>", "<bos>", "<unk>", "<|turn>", "<turn|>", "<|channel>", "<channel|>"] {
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

fn det_vals(seed: u64, n: usize, scale: f32, center: f32) -> Vec<f32> {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            center + ((x as f32 / u64::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn write_gemma4_serve_gguf(path: &Path, window: u32) {
    let (d, im, h, hd_swa, hd_glo, n_layers) = (48usize, 48, 2, 64, 128, 6);
    let (n_exp, top_k, eff) = (4usize, 2, 32);
    let is_swa = vec![true, true, true, true, true, false];
    let hkv = vec![2u32, 2, 2, 2, 2, 1];
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::U32(im as u32)),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.dimension_count".into(), Value::U32(hd_glo as u32)),
        ("gemma4.rope.dimension_count_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(window)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)),
        ("gemma4.vocab_size".into(), Value::U32(V as u32)),
        ("gemma4.expert_count".into(), Value::U32(n_exp as u32)),
        ("gemma4.expert_used_count".into(), Value::U32(top_k as u32)),
        ("gemma4.expert_feed_forward_length".into(), Value::U32(eff as u32)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut seed = 0x6499_8877u64;
    let push_f32 = |specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, dims: Vec<usize>, vals: &[f32]| {
        blobs.push(vals.iter().flat_map(|v| v.to_le_bytes()).collect());
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    let mut add = |specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, dims: Vec<usize>, scale: f32, center: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        push_f32(specs, blobs, name, dims, &det_vals(seed, n, scale, center));
    };
    add(&mut specs, &mut blobs, "token_embd.weight".into(), vec![d, V], 0.3, 0.0);
    add(&mut specs, &mut blobs, "output_norm.weight".into(), vec![d], 0.2, 1.0);
    let rf: Vec<f32> = (0..hd_glo / 2)
        .map(|j| if j < hd_glo / 8 { 1.0 } else { f32::INFINITY })
        .collect();
    push_f32(&mut specs, &mut blobs, "rope_freqs.weight".into(), vec![hd_glo / 2], &rf);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hk = hkv[i] as usize;
        add(&mut specs, &mut blobs, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("attn_q.weight"), vec![d, h * hd], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("attn_k.weight"), vec![d, hk * hd], 0.2, 0.0);
        if swa { add(&mut specs, &mut blobs, p("attn_v.weight"), vec![d, hk * hd], 0.2, 0.0); }
        add(&mut specs, &mut blobs, p("attn_output.weight"), vec![h * hd, d], 0.15, 0.0);
        add(&mut specs, &mut blobs, p("attn_q_norm.weight"), vec![hd], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("attn_k_norm.weight"), vec![hd], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("post_attention_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("ffn_gate.weight"), vec![d, im], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_up.weight"), vec![d, im], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_down.weight"), vec![im, d], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("post_ffw_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut specs, &mut blobs, p("layer_output_scale.weight"), vec![1], &[0.92]);
        add(&mut specs, &mut blobs, p("ffn_gate_inp.weight"), vec![d, n_exp], 0.4, 0.0);
        add(&mut specs, &mut blobs, p("ffn_gate_inp.scale"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("ffn_gate_up_exps.weight"), vec![d, 2 * eff, n_exp], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_down_exps.weight"), vec![eff, d, n_exp], 0.2, 0.0);
        push_f32(&mut specs, &mut blobs, p("ffn_down_exps.scale"), vec![n_exp], &[0.85, 1.1, 0.9, 1.15]);
        add(&mut specs, &mut blobs, p("pre_ffw_norm_2.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("post_ffw_norm_1.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("post_ffw_norm_2.weight"), vec![d], 0.2, 1.0);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for b in &blobs { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();
}

struct TestServer {
    addr: SocketAddr,
    shutdown: ShutdownHandle,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl TestServer {
    fn start(model: LlamaModel, cfg: ServeConfig) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::channel();
        let tok = build_tokenizer();
        let thread = std::thread::spawn(move || {
            let _ = serve_with_listener(listener, &model, &tok, cfg, Some(tx));
        });
        let shutdown = rx.recv_timeout(Duration::from_secs(15)).expect("server failed to start");
        Self { addr, shutdown, thread: Some(thread) }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.shutdown.shutdown();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn http_raw(addr: SocketAddr, req: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    (code, body.to_string())
}

fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    http_raw(addr, &format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"))
}

fn http_post(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    http_raw(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

fn completion_with_logprobs(addr: SocketAddr, prompt: &str, max_tokens: usize) -> (String, usize, Vec<f64>) {
    let body = format!(
        r#"{{"model":"test","prompt":{},"max_tokens":{max_tokens},"temperature":0,"logprobs":1}}"#,
        json::Json::String(prompt.to_string()).to_json()
    );
    let (code, resp) = http_post(addr, "/v1/completions", &body);
    assert_eq!(code, 200, "HTTP {code}: {resp}");
    let v = json::parse(&resp).unwrap();
    let choice = &v.get("choices").unwrap().as_array().unwrap()[0];
    let text = choice.get("text").unwrap().as_str().unwrap().to_string();
    let cached = v
        .get("usage")
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(json::Json::as_u64)
        .unwrap_or(0) as usize;
    let lps: Vec<f64> = choice
        .get("logprobs")
        .unwrap()
        .get("token_logprobs")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .filter_map(json::Json::as_f64)
        .collect();
    assert_eq!(lps.len(), max_tokens, "expected {max_tokens} logprobs, got {}", lps.len());
    assert!(lps.iter().all(|x| x.is_finite()), "non-finite logprobs: {lps:?}");
    (text, cached, lps)
}

fn serve_cfg(paged_kv: bool, slots: usize, ctx_size: usize, prefill_chunk: usize) -> ServeConfig {
    ServeConfig {
        paged_kv,
        slots,
        ctx_size,
        prefill_chunk,
        kv_config: KvCacheConfig { prefill_chunk: Some(prefill_chunk), ..Default::default() },
        ..ServeConfig::default()
    }
}

/// End-to-end HTTP `serve --paged-kv` proof for non-PLE `Gemma4` (parallel Dense + MoE):
/// 1. `GET /props` reports `"paged_kv": true`.
/// 2. Exact GPU == Exact CPU == contiguous serve parity (`Exact` & `Flash`).
/// 3. Exact continuation reuse, same-slot rewind within ring, and clean `Fresh` reset when
///    SWA rewind target precedes retained SWA ring history (with exact parity vs fresh server).
/// 4. Fast GPU `--paged-kv --attn flash` concurrent 2-slot repeatability.
#[test]
fn paged_kv_serve_gemma4_exact_flash_swa_rewind_and_fast_concurrent() {
    let path = TmpPath::new("rmx-serve-paged-g4", "gemma4.gguf");
    let window = 4u32;
    write_gemma4_serve_gguf(&path, window);
    let load = |dev: Device, mode: ExecMode, attn: AttnImpl| {
        let mut m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        m.exec_mode = mode;
        m.attn_impl = attn;
        m
    };

    // 1 & 2. Exact GPU == Exact CPU == contiguous serve parity across Exact & Flash.
    let prompt_a = "Gemma4 global paged prefix!";
    let prompt_cont = "Gemma4 global paged prefix! next";
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let s_contig = TestServer::start(load(Device::Gpu, ExecMode::Exact, attn), serve_cfg(false, 1, 512, 64));
        let s_gpu = TestServer::start(load(Device::Gpu, ExecMode::Exact, attn), serve_cfg(true, 1, 512, 64));
        let s_cpu = TestServer::start(load(Device::Cpu, ExecMode::Exact, attn), serve_cfg(true, 1, 512, 64));

        let (code, props_body) = http_get(s_gpu.addr, "/props");
        assert_eq!(code, 200);
        assert_eq!(
            json::parse(&props_body).unwrap().get("paged_kv").and_then(json::Json::as_bool),
            Some(true)
        );

        let (tc, _, lpc) = completion_with_logprobs(s_contig.addr, prompt_a, 4);
        let (tg, _, lpg) = completion_with_logprobs(s_gpu.addr, prompt_a, 4);
        let (tu, _, lpu) = completion_with_logprobs(s_cpu.addr, prompt_a, 4);
        assert_eq!((&tg, &lpg), (&tc, &lpc), "Gemma4 paged GPU != contiguous ({attn:?})");
        assert_eq!((&tg, &lpg), (&tu, &lpu), "Gemma4 paged GPU != CPU ({attn:?})");

        // Exact continuation + partial same-slot rewind within retained ring.
        let (tc2, _, lpc2) = completion_with_logprobs(s_contig.addr, prompt_cont, 4);
        let (tg2, cached2, lpg2) = completion_with_logprobs(s_gpu.addr, prompt_cont, 4);
        assert_eq!(cached2, prompt_a.len(), "expected exact continuation reuse ({attn:?})");
        assert_eq!((&tg2, &lpg2), (&tc2, &lpc2), "Gemma4 continuation parity ({attn:?})");
    }

    // 3. SWA rewind past retained ring resets cleanly to `Fresh` (`cached_tokens == 0`, exact parity vs fresh server).
    let prefill_chunk = 256usize;
    let ring = paged_swa_ring_rows(window as usize, Some(prefill_chunk));
    assert_eq!(ring, 320);
    let long_prefix: String = (0..(ring + 20)).map(|i| (b'a' + (i % 26) as u8) as char).collect();
    let short_divergent = format!("{}ZZZZZZ", &long_prefix[..12]);
    let s_rewind = TestServer::start(
        load(Device::Gpu, ExecMode::Exact, AttnImpl::Exact),
        serve_cfg(true, 1, 2048, prefill_chunk),
    );
    let _ = completion_with_logprobs(s_rewind.addr, &long_prefix, 2);
    // Rewind target is 12 < (ring + 20) - ring = 20 -> precedes retained SWA ring history -> Fresh reset!
    let (rw_txt, rw_cached, rw_lps) = completion_with_logprobs(s_rewind.addr, &short_divergent, 5);
    assert_eq!(rw_cached, 0, "SWA rewind past ring must reset Fresh (cached_tokens == 0)");
    let s_fresh = TestServer::start(
        load(Device::Gpu, ExecMode::Exact, AttnImpl::Exact),
        serve_cfg(true, 1, 2048, prefill_chunk),
    );
    let (fr_txt, fr_cached, fr_lps) = completion_with_logprobs(s_fresh.addr, &short_divergent, 5);
    assert_eq!(fr_cached, 0);
    assert_eq!((&rw_txt, &rw_lps), (&fr_txt, &fr_lps), "SWA Fresh-reset continuation must match fresh server");

    // 4. Fast GPU `--paged-kv --attn flash`: exact-anchor cross-slot radix sharing + concurrent 2-slot batch.
    let anchor = "Gemma4 shared anchor!";
    let run_fast_concurrent = || {
        let srv = TestServer::start(
            load(Device::Gpu, ExecMode::Fast, AttnImpl::Flash),
            serve_cfg(true, 2, 512, 64),
        );
        // Prime exact anchor in PagedRadixCache (exact-anchor-only SWA radix entry).
        let _ = completion_with_logprobs(srv.addr, anchor, 1);
        let bar = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for prompt in ["Gemma4 shared anchor! one", "Gemma4 shared anchor! two"] {
            let addr = srv.addr;
            let b = Arc::clone(&bar);
            handles.push(std::thread::spawn(move || {
                b.wait();
                completion_with_logprobs(addr, prompt, 6)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<_>>()
    };
    let r1 = run_fast_concurrent();
    let r2 = run_fast_concurrent();
    for i in 0..2 {
        assert_eq!(r1[i].1, anchor.len(), "slot {i} expected exact-anchor radix reuse");
        assert_eq!(r2[i].1, anchor.len(), "slot {i} expected exact-anchor radix reuse on replay");
        assert_eq!(r1[i].0, r2[i].0, "Fast Gemma4 concurrent text replay mismatch on slot {i}");
        for (a, b) in r1[i].2.iter().zip(&r2[i].2) {
            assert!((a - b).abs() <= 1e-4, "Fast Gemma4 concurrent logprob replay diff: {a} vs {b}");
        }
    }

    // 5. Mismatched `kv_config.prefill_chunk < ServeConfig.prefill_chunk`: paged prefill clamps
    //    safely to `max_swa_append_tokens` (`ring - window + 1 = 61`) instead of failing mid-request.
    let mut cfg_mismatch = serve_cfg(true, 1, 512, 256);
    cfg_mismatch.kv_config.prefill_chunk = Some(60); // window=4 -> ring=64, max_swa_append=61 < 256!
    let s_mismatch = TestServer::start(load(Device::Gpu, ExecMode::Exact, AttnImpl::Exact), cfg_mismatch);
    let s_ref_chunk = TestServer::start(load(Device::Gpu, ExecMode::Exact, AttnImpl::Exact), serve_cfg(true, 1, 512, 61));
    let long_prompt: String = (0..180).map(|i| (b'A' + (i % 26) as u8) as char).collect();
    let (tm, _, lpm) = completion_with_logprobs(s_mismatch.addr, &long_prompt, 4);
    let (tr, _, lpr) = completion_with_logprobs(s_ref_chunk.addr, &long_prompt, 4);
    assert_eq!((&tm, &lpm), (&tr, &lpr), "clamped mismatched prefill_chunk must match chunk=61 reference");
}

fn write_gemma4_ple_serve_gguf(path: &Path) {
    let (d, im, h, hd, v, n_layers, d_ple) = (32usize, 32, 2, 16, V, 4, 8);
    let is_swa = vec![true, true, false, false];
    let hkv = vec![2u32, 2, 1, 0];
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::U32(im as u32)),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(4)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.attention.shared_kv_layers".into(), Value::U32(1)),
        ("gemma4.embedding_length_per_layer_input".into(), Value::U32(d_ple as u32)),
        ("gemma4.vocab_size_per_layer_input".into(), Value::U32(v as u32)),
        ("gemma4.vocab_size".into(), Value::U32(v as u32)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut add = |name: String, dims: &[usize]| {
        blobs.push(vec![0u8; dims.iter().product::<usize>() * 4]);
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: dims.to_vec() });
    };
    add("token_embd.weight".into(), &[d, v]);
    add("output_norm.weight".into(), &[d]);
    add("per_layer_token_embd.weight".into(), &[n_layers * d_ple, v]);
    add("per_layer_model_proj.weight".into(), &[d, n_layers * d_ple]);
    add("per_layer_proj_norm.weight".into(), &[d_ple]);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), &[d]);
        add(p("attn_q.weight"), &[d, h * hd]);
        if i < 3 {
            let hk = hkv[i] as usize;
            add(p("attn_k.weight"), &[d, hk * hd]);
            if is_swa[i] { add(p("attn_v.weight"), &[d, hk * hd]); }
            add(p("attn_k_norm.weight"), &[hd]);
        }
        add(p("attn_output.weight"), &[h * hd, d]);
        add(p("attn_q_norm.weight"), &[hd]);
        add(p("post_attention_norm.weight"), &[d]);
        add(p("ffn_norm.weight"), &[d]);
        add(p("ffn_gate.weight"), &[d, im]);
        add(p("ffn_up.weight"), &[d, im]);
        add(p("ffn_down.weight"), &[im, d]);
        add(p("post_ffw_norm.weight"), &[d]);
        add(p("inp_gate.weight"), &[d, d_ple]);
        add(p("proj.weight"), &[d_ple, d]);
        add(p("post_norm.weight"), &[d]);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for b in &blobs { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();
}

/// Public `serve_with_listener` entry-point refusal precedence for Gemma 4 `--paged-kv`:
/// 1. Multi-slot paged PLE returns paged PLE error (NOT contiguous SingleSlotOnly).
/// 2. Shared-K=V V2b (`tq-k4v2`/`tq-k3v2`) returns shared-K=V V2b error on BOTH CPU and Fast GPU
///    (NOT generic sealed/Fast error).
/// 3. Explicit non-dense / sparse (`Q8`, `Tq4`, `TqK8V4`, `SealedTq4`, `dyadic_sparse`) returns
///    Gemma 4 dense-only error (NOT generic Q8/sealed error).
/// 4. `KvQuant::Auto` resolves cleanly to dense on non-PLE Gemma 4.
#[test]
fn paged_kv_serve_gemma4_public_entrypoint_refusal_precedence() {
    let want_ple = "--paged-kv: Gemma 4 PLE / KV-sharing models are not supported in paged serve yet";
    let want_v2b = "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes";
    let want_dense = "--paged-kv: Gemma 4 paged KV supports dense unquantised global KV only";
    let tok = build_tokenizer();

    // 1. Multi-slot paged PLE model via public `serve_with_listener`.
    let p_ple = TmpPath::new("rmx-serve-g4-ple-pub", "ple.gguf");
    write_gemma4_ple_serve_gguf(&p_ple);
    let ple_model = Gguf::open(&p_ple, Device::Cpu).unwrap().load_model().unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let err = serve_with_listener(l, &ple_model, &tok, serve_cfg(true, 2, 512, 64), None).err().unwrap();
    assert!(matches!(err, Error::Unsupported(ref msg) if msg == want_ple), "multi-slot paged PLE: {err:?}");

    // 2. Shared-K=V V2b on BOTH CPU (`Exact`) and Fast GPU (`Fast`) via public `serve_with_listener`.
    let p_g4 = TmpPath::new("rmx-serve-g4-keqv-pub", "gemma4.gguf");
    write_gemma4_serve_gguf(&p_g4, 4);
    for (dev, mode) in [(Device::Cpu, ExecMode::Exact), (Device::Gpu, ExecMode::Fast)] {
        let mut model = Gguf::open(&p_g4, dev).unwrap().load_model().unwrap();
        model.exec_mode = mode;
        for q in [KvQuant::TqK4V2, KvQuant::TqK3V2] {
            let mut cfg = serve_cfg(true, 2, 512, 64);
            cfg.kv_config.quant = Some(q);
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let err = serve_with_listener(l, &model, &tok, cfg, None).err().unwrap();
            assert!(matches!(err, Error::Unsupported(ref msg) if msg == want_v2b), "{dev:?}/{mode:?}/{q:?}: {err:?}");
        }
        // 3. Explicit non-dense / sparse via public `serve_with_listener`.
        for kv in [
            KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::TqK8V4), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() },
            KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(4)), ..Default::default() },
        ] {
            let mut cfg = serve_cfg(true, 2, 512, 64);
            cfg.kv_config = kv;
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let err = serve_with_listener(l, &model, &tok, cfg, None).err().unwrap();
            assert!(matches!(err, Error::Unsupported(ref msg) if msg == want_dense), "{dev:?}/{kv:?}: {err:?}");
        }
    }

    // 4. `KvQuant::Auto` resolves cleanly to dense on non-PLE Gemma 4.
    let mut cfg_auto = serve_cfg(true, 1, 512, 64);
    cfg_auto.kv_config.quant = Some(KvQuant::Auto);
    let model_auto = Gguf::open(&p_g4, Device::Cpu).unwrap().load_model().unwrap();
    let srv = TestServer::start(model_auto, cfg_auto);
    let (code, body) = http_get(srv.addr, "/props");
    assert_eq!(code, 200, "/props failed: {body}");
    assert_eq!(json::parse(&body).unwrap().get("paged_kv").and_then(json::Json::as_bool), Some(true));
}

/// Process/CLI pre-load tests with header-only GGUFs (missing weight tensors) & safetensors
/// config-only directories (ZERO `.safetensors` files): asserts exit `2` + exact pinned stderr
/// across standalone `serve`, multi-model `-m ALIAS=PATH`, and `--models-config`.
#[test]
fn gemma4_paged_startup_refuses_before_weights() {
    use std::process::Command;

    let want_ple = "--paged-kv: Gemma 4 PLE / KV-sharing models are not supported in paged serve yet";
    let want_v2b = "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes";
    let want_dense = "--paged-kv: Gemma 4 paged KV supports dense unquantised global KV only";
    let bin = env!("CARGO_BIN_EXE_rustymetal");

    let run = |args: &[&str]| -> (Option<i32>, String) {
        let out = Command::new(bin).args(args).output().expect("spawn rustymetal");
        (out.status.code(), String::from_utf8_lossy(&out.stderr).trim().to_string())
    };

    // 1. Header-only GGUFs (missing almost all weight tensors so `load_model()` would fail!).
    let dir = TmpPath::dir("rmx-cli-g4-hdr", "cases");
    let p_ple_gguf = dir.join("g4_ple_hdr.gguf");
    let w_ple = GgufWriter::new(
        std::fs::File::create(&p_ple_gguf).unwrap(),
        &[
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.attention.shared_kv_layers".into(), Value::U32(2)),
            ("gemma4.embedding_length_per_layer_input".into(), Value::U32(16)),
        ],
        vec![],
    )
    .unwrap();
    w_ple.finish().unwrap();

    let p_keqv_gguf = dir.join("g4_keqv_hdr.gguf");
    let mut w_keqv = GgufWriter::new(
        std::fs::File::create(&p_keqv_gguf).unwrap(),
        &[
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.attention.sliding_window".into(), Value::U32(512)),
            ("gemma4.attention.sliding_window_pattern".into(), Value::U32(6)),
        ],
        vec![TensorSpec { name: "blk.5.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![4, 4] }],
    )
    .unwrap();
    w_keqv.write_tensor(&[0u8; 4 * 4 * 4]).unwrap();
    w_keqv.finish().unwrap();

    // 2. Safetensors config-only directories (ONLY `config.json`, ZERO `.safetensors` files!).
    let st_ple = dir.join("st_ple");
    std::fs::create_dir_all(&st_ple).unwrap();
    std::fs::write(
        st_ple.join("config.json"),
        r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","num_hidden_layers":6,
            "hidden_size_per_layer_input":16,"num_kv_shared_layers":2,"attention_k_eq_v":true}}"#,
    )
    .unwrap();

    let st_keqv = dir.join("st_keqv");
    std::fs::create_dir_all(&st_keqv).unwrap();
    std::fs::write(
        st_keqv.join("config.json"),
        r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","num_hidden_layers":6,
            "attention_k_eq_v":true,"sliding_window":512}}"#,
    )
    .unwrap();

    let ple_g = p_ple_gguf.to_str().unwrap();
    let keqv_g = p_keqv_gguf.to_str().unwrap();
    let ple_s = st_ple.to_str().unwrap();
    let keqv_s = st_keqv.to_str().unwrap();

    // Standalone CLI checks (GGUF header-only & safetensors config-only).
    for (args, want) in [
        (vec!["serve", "--paged-kv", "--slots", "2", ple_g], want_ple),
        (vec!["serve", "--paged-kv", "--slots", "2", ple_s], want_ple),
        (vec!["serve", "--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", keqv_g], want_v2b),
        (vec!["serve", "--paged-kv", "--fast", "--kv-quant", "tq-k3v2", keqv_g], want_v2b),
        (vec!["serve", "--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", keqv_s], want_v2b),
        (vec!["serve", "--paged-kv", "--fast", "--kv-quant", "tq-k3v2", keqv_s], want_v2b),
        (vec!["serve", "--paged-kv", "--kv-quant", "q8", keqv_g], want_dense),
        (vec!["serve", "--paged-kv", "--kv-quant", "tq4", keqv_s], want_dense),
        (vec!["serve", "--paged-kv", "--kv-sparse-top-k", "8", keqv_g], want_dense),
        (vec!["serve", "--paged-kv", "--kv-sparse-top-k", "8", keqv_s], want_dense),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "{args:?}: stderr mismatch");
    }

    // Multi-model `-m ALIAS=PATH` pre-load checks.
    let m_ple = format!("g4={ple_g}");
    let m_keqv = format!("g4={keqv_s}");
    for (args, want) in [
        (vec!["serve", "--paged-kv", "-m", m_ple.as_str()], want_ple),
        (vec!["serve", "--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", "-m", m_keqv.as_str()], want_v2b),
        (vec!["serve", "--paged-kv", "--kv-quant", "q8", "-m", m_keqv.as_str()], want_dense),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "{args:?}: stderr mismatch");
    }

    // `--models-config` pre-load checks.
    for (name, path_json, extra, want) in [
        ("ple.json", ple_s, "", want_ple),
        ("v2b_cpu.json", keqv_g, r#","cpu":true,"kv_quant":"tq-k4v2""#, want_v2b),
        ("dense_q8.json", keqv_s, r#","kv_quant":"q8""#, want_dense),
    ] {
        let cfg_p = dir.join(name);
        let body = format!(
            r#"{{"models":[{{"alias":"g4","path":{},"paged_kv":true{extra}}}]}}"#,
            json::Json::String(path_json.to_string()).to_json()
        );
        std::fs::write(&cfg_p, body).unwrap();
        let (code, stderr) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        assert_eq!(code, Some(2), "--models-config {name}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "--models-config {name}: stderr mismatch");
    }

    // 3. Split GGUF header-only cases (zero weight mapping):
    //    (a) Early PLE metadata on shard 1 with MISSING sibling shard 2 -> refuses immediately.
    let split_ple_s1 = dir.join("g4_split_ple-00001-of-00002.gguf");
    GgufWriter::new(
        std::fs::File::create(&split_ple_s1).unwrap(),
        &[
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("split.no".into(), Value::U16(0)),
            ("split.count".into(), Value::U16(2)),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.embedding_length_per_layer_input".into(), Value::U32(16)),
        ],
        vec![],
    )
    .unwrap()
    .finish()
    .unwrap();
    //    (b) Cross-shard global `attn_k` only (shard 1 metadata-only, shard 2 holds `blk.5.attn_k.weight`).
    let split_keqv_s1 = dir.join("g4_split_keqv-00001-of-00002.gguf");
    let split_keqv_s2 = dir.join("g4_split_keqv-00002-of-00002.gguf");
    GgufWriter::new(
        std::fs::File::create(&split_keqv_s1).unwrap(),
        &[
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("split.no".into(), Value::U16(0)),
            ("split.count".into(), Value::U16(2)),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.attention.sliding_window".into(), Value::U32(512)),
            ("gemma4.attention.sliding_window_pattern".into(), Value::U32(6)),
        ],
        vec![],
    )
    .unwrap()
    .finish()
    .unwrap();
    let mut ws2 = GgufWriter::new(
        std::fs::File::create(&split_keqv_s2).unwrap(),
        &[("split.no".into(), Value::U16(1)), ("split.count".into(), Value::U16(2))],
        vec![TensorSpec { name: "blk.5.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![4, 4] }],
    )
    .unwrap();
    ws2.write_tensor(&[0u8; 4 * 4 * 4]).unwrap();
    ws2.finish().unwrap();
    //    (c) Cross-shard global `attn_k` on shard 1 and `attn_v` on shard 2 -> NOT shared K=V (dense-only error).
    let split_kv_s1 = dir.join("g4_split_kv-00001-of-00002.gguf");
    let split_kv_s2 = dir.join("g4_split_kv-00002-of-00002.gguf");
    let mut wkv1 = GgufWriter::new(
        std::fs::File::create(&split_kv_s1).unwrap(),
        &[
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("split.no".into(), Value::U16(0)),
            ("split.count".into(), Value::U16(2)),
            ("gemma4.block_count".into(), Value::U32(6)),
            ("gemma4.attention.sliding_window".into(), Value::U32(512)),
            ("gemma4.attention.sliding_window_pattern".into(), Value::U32(6)),
        ],
        vec![TensorSpec { name: "blk.5.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![4, 4] }],
    )
    .unwrap();
    wkv1.write_tensor(&[0u8; 4 * 4 * 4]).unwrap();
    wkv1.finish().unwrap();
    let mut wkv2 = GgufWriter::new(
        std::fs::File::create(&split_kv_s2).unwrap(),
        &[("split.no".into(), Value::U16(1)), ("split.count".into(), Value::U16(2))],
        vec![TensorSpec { name: "blk.5.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![4, 4] }],
    )
    .unwrap();
    wkv2.write_tensor(&[0u8; 4 * 4 * 4]).unwrap();
    wkv2.finish().unwrap();

    // 4. Safetensors wrapper `config.json` (non-Gemma root `model_type`, nested `text_config.model_type = "gemma4_text"`).
    let st_wrap_ple = dir.join("st_wrap_ple");
    std::fs::create_dir_all(&st_wrap_ple).unwrap();
    std::fs::write(
        st_wrap_ple.join("config.json"),
        r#"{"model_type":"custom_vlm_wrapper","text_config":{"model_type":"gemma4_text","num_hidden_layers":6,
            "hidden_size_per_layer_input":16,"num_kv_shared_layers":2,"attention_k_eq_v":true}}"#,
    )
    .unwrap();
    let st_wrap_keqv = dir.join("st_wrap_keqv");
    std::fs::create_dir_all(&st_wrap_keqv).unwrap();
    std::fs::write(
        st_wrap_keqv.join("config.json"),
        r#"{"model_type":"custom_vlm_wrapper","text_config":{"model_type":"gemma4_text","num_hidden_layers":6,
            "attention_k_eq_v":true,"sliding_window":512}}"#,
    )
    .unwrap();

    for (args, want) in [
        (vec!["serve", "--paged-kv", "--slots", "2", split_ple_s1.to_str().unwrap()], want_ple),
        (vec!["serve", "--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", split_keqv_s1.to_str().unwrap()], want_v2b),
        (vec!["serve", "--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", split_kv_s1.to_str().unwrap()], want_dense),
        (vec!["serve", "--paged-kv", "--slots", "2", st_wrap_ple.to_str().unwrap()], want_ple),
        (vec!["serve", "--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", st_wrap_keqv.to_str().unwrap()], want_v2b),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "{args:?}: stderr mismatch");
    }
    for (name, path_p, extra, want) in [
        ("wrap_ple.json", &st_wrap_ple, "", want_ple),
        ("wrap_v2b.json", &st_wrap_keqv, r#","cpu":true,"kv_quant":"tq-k4v2""#, want_v2b),
    ] {
        let cfg_p = dir.join(name);
        let body = format!(
            r#"{{"models":[{{"alias":"g4","path":{},"paged_kv":true{extra}}}]}}"#,
            json::Json::String(path_p.to_str().unwrap().to_string()).to_json()
        );
        std::fs::write(&cfg_p, body).unwrap();
        let (code, stderr) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        assert_eq!(code, Some(2), "--models-config {name}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "--models-config {name}: stderr mismatch");
    }
}
