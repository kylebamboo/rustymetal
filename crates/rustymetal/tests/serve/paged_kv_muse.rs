//! End-to-end HTTP `rustymetal serve --paged-kv` integration tests for Slice 1 Muse-Glimmer:
//! - `GET /props` reports `"paged_kv": true`
//! - Exact GPU == Exact CPU == contiguous serve parity on `/v1/completions` (`Exact` & `Flash`)
//! - Exact continuation reuse, same-slot rewind, and SWA rewind-past-ring clean `Fresh` reset
//! - Fast GPU `--paged-kv --attn flash` concurrent 2-slot batch + exact-anchor radix sharing
//! - Public `serve_with_listener` refusal precedence & `--kv-quant auto` -> dense resolution
//! - CLI / `-m` / `--models-config` pre-load header-only refusals & admission checks.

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
    for sp in ["<pad>", "<eos>", "<bos>", "<unk>", "<|start|>", "<|end|>", "<|eom|>", "<|eot|>"] {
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

fn write_muse_serve_gguf(path: &Path, window: u32, hd: usize, is_swa: Vec<bool>) {
    let (d, im, h, hkv, n_layers) = (48usize, 64, 4, 2, is_swa.len());
    let k = |s: &str| format!("muse-glimmer.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(4096)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.sliding_window"), Value::U32(window)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa))),
        (k("logit_scale"), Value::F32(0.196_116_13)),
        (k("final_logit_softcapping"), Value::F32(20.0)),
        (k("vocab_size"), Value::U32(V as u32)),
    ];
    let (mut specs, mut blobs): (Vec<TensorSpec>, Vec<Vec<u8>>) = (Vec::new(), Vec::new());
    let mut seed = 0x5150_7788u64;
    let mut add = |name: String, dims: Vec<usize>, scale: f32, center: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        blobs.push(det_vals(seed, n, scale, center).iter().flat_map(|v| v.to_le_bytes()).collect());
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    add("token_embd.weight".into(), vec![d, V], 0.3, 0.0);
    add("output_norm.weight".into(), vec![d], 0.2, 1.0);
    add("output.weight".into(), vec![d, V], 0.4, 0.0);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), vec![d], 0.2, 1.0);
        add(p("attn_q.weight"), vec![d, h * hd], 0.2, 0.0);
        add(p("attn_k.weight"), vec![d, hkv * hd], 0.2, 0.0);
        add(p("attn_v.weight"), vec![d, hkv * hd], 0.2, 0.0);
        add(p("attn_output.weight"), vec![h * hd, d], 0.15, 0.0);
        add(p("attn_q_norm.weight"), vec![hd], 0.2, 1.5);
        add(p("attn_k_norm.weight"), vec![hd], 0.2, 1.0);
        add(p("attn_gate.weight"), vec![d, h * hd], 0.3, 0.0);
        add(p("post_attention_norm.weight"), vec![d], 0.2, 1.0);
        add(p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        add(p("ffn_gate.weight"), vec![d, im], 0.2, 0.0);
        add(p("ffn_up.weight"), vec![d, im], 0.2, 0.0);
        add(p("ffn_down.weight"), vec![im, d], 0.2, 0.0);
        add(p("post_ffw_norm.weight"), vec![d], 0.2, 1.0);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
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
    assert_eq!(lps.len(), max_tokens);
    assert!(lps.iter().all(|x| x.is_finite()));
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

#[test]
fn paged_kv_serve_muse_exact_flash_swa_rewind_and_fast_concurrent() {
    let path = TmpPath::new("rmx-serve-paged-muse", "muse.gguf");
    let window = 4u32;
    write_muse_serve_gguf(&path, window, 64, vec![true, true, true, false]);
    let load = |dev: Device, mode: ExecMode, attn: AttnImpl| {
        let mut m = Gguf::open(&path, dev).unwrap().load_model().unwrap();
        m.exec_mode = mode;
        m.attn_impl = attn;
        m
    };

    // 1. Exact GPU == Exact CPU == contiguous serve parity across Exact & Flash + `/props` `paged_kv: true`.
    let prompt_a = "Muse-Glimmer paged prefix!";
    let prompt_cont = "Muse-Glimmer paged prefix! next";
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
        assert_eq!((&tg, &lpg), (&tc, &lpc), "Muse paged GPU != contiguous ({attn:?})");
        assert_eq!((&tg, &lpg), (&tu, &lpu), "Muse paged GPU != CPU ({attn:?})");

        let (tc2, _, lpc2) = completion_with_logprobs(s_contig.addr, prompt_cont, 4);
        let (tg2, cached2, lpg2) = completion_with_logprobs(s_gpu.addr, prompt_cont, 4);
        assert_eq!(cached2, prompt_a.len(), "expected exact continuation reuse ({attn:?})");
        assert_eq!((&tg2, &lpg2), (&tc2, &lpc2), "Muse continuation parity ({attn:?})");
    }

    // 2. SWA rewind past retained ring resets cleanly to `Fresh` (`cached_tokens == 0`, exact parity vs fresh server).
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
    let (rw_txt, rw_cached, rw_lps) = completion_with_logprobs(s_rewind.addr, &short_divergent, 5);
    assert_eq!(rw_cached, 0, "SWA rewind past ring must reset Fresh");
    let s_fresh = TestServer::start(
        load(Device::Gpu, ExecMode::Exact, AttnImpl::Exact),
        serve_cfg(true, 1, 2048, prefill_chunk),
    );
    let (fr_txt, fr_cached, fr_lps) = completion_with_logprobs(s_fresh.addr, &short_divergent, 5);
    assert_eq!(fr_cached, 0);
    assert_eq!((&rw_txt, &rw_lps), (&fr_txt, &fr_lps));

    // 3. Fast GPU `--paged-kv --attn flash`: exact-anchor cross-slot radix sharing + concurrent 2-slot batch.
    let anchor = "Muse shared anchor!";
    let run_fast_concurrent = || {
        let srv = TestServer::start(
            load(Device::Gpu, ExecMode::Fast, AttnImpl::Flash),
            serve_cfg(true, 2, 512, 64),
        );
        let _ = completion_with_logprobs(srv.addr, anchor, 1);
        let bar = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for prompt in ["Muse shared anchor! one", "Muse shared anchor! two"] {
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
        assert_eq!(r1[i].1, anchor.len());
        assert_eq!(r2[i].1, anchor.len());
        assert_eq!(r1[i].0, r2[i].0);
        for (a, b) in r1[i].2.iter().zip(&r2[i].2) {
            assert!((a - b).abs() <= 1e-4, "Fast Muse concurrent logprob replay diff: {a} vs {b}");
        }
    }
}

#[test]
fn paged_kv_serve_muse_public_entrypoint_refusals_and_auto() {
    let want_dense = "--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only";
    let want_dyn = "--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4";
    let want_allswa = "--paged-kv: Muse-Glimmer requires at least one global NoPE layer";
    let tok = build_tokenizer();

    let p_ok = TmpPath::new("rmx-serve-muse-pub", "ok.gguf");
    write_muse_serve_gguf(&p_ok, 4, 16, vec![true, true, true, false]);
    for (dev, mode) in [(Device::Cpu, ExecMode::Exact), (Device::Gpu, ExecMode::Fast)] {
        let mut model = Gguf::open(&p_ok, dev).unwrap().load_model().unwrap();
        model.exec_mode = mode;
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
            assert!(matches!(err, Error::Unsupported(ref m) if m == want_dense), "{dev:?}/{kv:?}: {err:?}");
        }
    }

    // Dynamic RoPE refused.
    let mut m_dyn = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    m_dyn.config.rope_scaling = rustymetal::rope::Scaling::Dynamic {
        factor: 2.0,
        max_position_embeddings: 4096.0,
    };
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let err = serve_with_listener(l, &m_dyn, &tok, serve_cfg(true, 1, 512, 64), None).err().unwrap();
    assert!(matches!(err, Error::Unsupported(ref m) if m == want_dyn), "dyn RoPE: {err:?}");

    // All-SWA refused.
    let p_swa = TmpPath::new("rmx-serve-muse-pub", "allswa.gguf");
    write_muse_serve_gguf(&p_swa, 4, 16, vec![true, true, true, true]);
    let m_swa = Gguf::open(&p_swa, Device::Cpu).unwrap().load_model().unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let err = serve_with_listener(l, &m_swa, &tok, serve_cfg(true, 1, 512, 64), None).err().unwrap();
    assert!(matches!(err, Error::Unsupported(ref m) if m == want_allswa), "all-SWA: {err:?}");

    // `KvQuant::Auto` resolves cleanly to dense on Muse-Glimmer.
    let mut cfg_auto = serve_cfg(true, 1, 512, 64);
    cfg_auto.kv_config.quant = Some(KvQuant::Auto);
    let m_auto = Gguf::open(&p_ok, Device::Cpu).unwrap().load_model().unwrap();
    let srv = TestServer::start(m_auto, cfg_auto);
    let (code, body) = http_get(srv.addr, "/props");
    assert_eq!(code, 200, "/props failed: {body}");
    assert_eq!(json::parse(&body).unwrap().get("paged_kv").and_then(json::Json::as_bool), Some(true));
}

#[test]
fn muse_paged_startup_refuses_before_weights_cli_and_router_config() {
    use std::process::Command;

    let want_dense = "--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only";
    let want_dyn = "--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4";
    let want_allswa = "--paged-kv: Muse-Glimmer requires at least one global NoPE layer";
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let run = |args: &[&str]| -> (Option<i32>, String) {
        let out = Command::new(bin).args(args).output().expect("spawn rustymetal");
        (out.status.code(), String::from_utf8_lossy(&out.stderr).trim().to_string())
    };

    let dir = TmpPath::dir("rmx-serve-muse-cli", "cases");
    let write_hdr = |name: &str, md: &[(String, Value)], emb_ty: Option<GgmlType>| -> String {
        let p = dir.join(name);
        let specs = match emb_ty {
            Some(ty) => vec![TensorSpec { name: "token_embd.weight".into(), ty, dims: vec![32, 64] }],
            None => vec![],
        };
        let mut w = GgufWriter::new(std::fs::File::create(&p).unwrap(), md, specs).unwrap();
        if let Some(ty) = emb_ty {
            let bpe = if ty == GgmlType::F32 { 4 } else { 2 };
            w.write_tensor(&vec![0u8; 32 * 64 * bpe]).unwrap();
        }
        w.finish().unwrap();
        p.to_str().unwrap().to_string()
    };
    let base_md = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        ("muse-glimmer.block_count".into(), Value::U32(4)),
        ("muse-glimmer.embedding_length".into(), Value::U32(32)),
        ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
        ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
        ("muse-glimmer.attention.key_length".into(), Value::U32(16)),
        ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)),
    ];
    let ok_hdr = write_hdr("ok.gguf", &base_md, Some(GgmlType::BF16));

    let mut dyn_md = base_md.clone();
    dyn_md.push(("muse-glimmer.rope.scaling.type".into(), Value::String("dynamic".into())));
    let dyn_hdr = write_hdr("dyn.gguf", &dyn_md, None);

    let mut swa_md = base_md.clone();
    swa_md.pop();
    swa_md.push(("muse-glimmer.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(vec![true; 4]))));
    let swa_hdr = write_hdr("allswa.gguf", &swa_md, None);

    let mut bad_pat_md = base_md.clone();
    bad_pat_md.pop();
    bad_pat_md.push(("muse-glimmer.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(vec![true, false]))));
    let bad_pat_hdr = write_hdr("bad_pat.gguf", &bad_pat_md, None);

    let bad_hkv_hdr = write_hdr(
        "bad_hkv.gguf",
        &[
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count_kv".into(), Value::U32(3)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(16)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ],
        None,
    );
    let bad_no_heads_hdr = write_hdr(
        "bad_no_heads.gguf",
        &[
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ],
        None,
    );
    let bad_emb_hdr = write_hdr(
        "bad_emb.gguf",
        &[
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.embedding_length".into(), Value::U32(30)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ],
        None,
    );
    let wide_hdr = write_hdr(
        "wide_d576.gguf",
        &[
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(576)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ],
        None,
    );

    let want_geom = "Muse-Glimmer paged KV geometry: ";
    let want_wide = "paged_kv: --attn flash requires head_dim <= 512 (got 576)";
    let want_f32_kv = "KV store dtype F32 under BF16 activations: an f32 store needs f32 activations (the embedding's dtype; f32 for a quantised GGUF embedding); this model's cache stores BF16";

    // Multi-`-m` pre-load checks (rules, malformed geometry, explicit wide Flash, incompatible kv-dtype).
    let m_ok = format!("mu={ok_hdr}");
    let m_dyn = format!("mu={dyn_hdr}");
    let m_swa = format!("mu={swa_hdr}");
    let m_bad_pat = format!("mu={bad_pat_hdr}");
    let m_bad_hkv = format!("mu={bad_hkv_hdr}");
    let m_bad_heads = format!("mu={bad_no_heads_hdr}");
    let m_bad_emb = format!("mu={bad_emb_hdr}");
    let m_wide = format!("mu={wide_hdr}");
    for (args, want, prefix) in [
        (vec!["serve", "--paged-kv", "--kv-quant", "q8", "-m", m_ok.as_str()], want_dense, false),
        (vec!["serve", "--paged-kv", "-m", m_dyn.as_str()], want_dyn, false),
        (vec!["serve", "--paged-kv", "-m", m_swa.as_str()], want_allswa, false),
        (vec!["serve", "--paged-kv", "-m", m_bad_pat.as_str()], want_geom, true),
        (vec!["serve", "--paged-kv", "-m", m_bad_hkv.as_str()], want_geom, true),
        (vec!["serve", "--paged-kv", "-m", m_bad_heads.as_str()], want_geom, true),
        (vec!["serve", "--paged-kv", "-m", m_bad_emb.as_str()], want_geom, true),
        (vec!["serve", "--paged-kv", "--attn", "flash", "-m", m_wide.as_str()], want_wide, false),
        (vec!["serve", "--paged-kv", "--kv-dtype", "f32", "-m", m_ok.as_str()], want_f32_kv, false),
        // Standalone positional checks for malformed geometry, explicit wide Flash, incompatible kv-dtype.
        (vec!["serve", "--paged-kv", bad_hkv_hdr.as_str()], want_geom, true),
        (vec!["serve", "--paged-kv", bad_emb_hdr.as_str()], want_geom, true),
        (vec!["serve", "--paged-kv", "--attn", "flash", wide_hdr.as_str()], want_wide, false),
        (vec!["serve", "--paged-kv", "--kv-dtype", "f32", ok_hdr.as_str()], want_f32_kv, false),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        if prefix {
            assert!(stderr.starts_with(want) && !stderr.contains("Format("), "{args:?}: stderr={stderr:?}");
        } else {
            assert_eq!(stderr, want, "{args:?}: stderr mismatch");
        }
    }

    // Auto attention on `head_dim = 576` stays eligible for Exact fallback (passes CLI validation -> exit 1 at load),
    // and `--f32-residual` makes `--kv-dtype f32` valid on BF16 embedding.
    for args in [
        vec!["serve", "--port", "0", "--paged-kv", "--attn", "auto", wide_hdr.as_str()],
        vec!["serve", "--port", "0", "--paged-kv", "--kv-dtype", "f32", "--f32-residual", ok_hdr.as_str()],
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(1), "{args:?}: should pass pre-load CLI validation and fail at weight load, stderr={stderr}");
        assert!(!stderr.contains("head_dim <= 512") && !stderr.contains("KV store dtype F32"), "{args:?}: {stderr}");
    }

    // Router preload budget excess (`-m` + `--memory-budget 1M` and `--models-config` + `"memory_budget": "1M"`)
    // exits `2` BEFORE binding/printing the listening banner with the pinned byte-count diagnostic.
    let (code, stderr) = run(&[
        "serve", "--paged-kv", "--ctx-size", "65536", "--slots", "4", "--memory-budget", "1M", "-m", m_ok.as_str(),
    ]);
    assert_eq!(code, Some(2), "-m preload budget must exit 2: {stderr}");
    assert!(
        stderr.starts_with("--paged-kv: working set requires ")
            && stderr.ends_with(" bytes, exceeding admission budget 1048576 bytes")
            && !stderr.contains("listening on"),
        "-m preload budget unexpected stderr: {stderr:?}"
    );

    // `--models-config` pre-load checks (rules, malformed geometry, explicit wide Flash, incompatible kv-dtype, preload budget).
    for (name, path_s, top, extra, want, prefix) in [
        ("dense_tq4.json", ok_hdr.as_str(), "", r#","kv_quant":"tq4""#, want_dense, false),
        ("dyn.json", dyn_hdr.as_str(), "", "", want_dyn, false),
        ("allswa.json", swa_hdr.as_str(), "", "", want_allswa, false),
        ("bad_pat.json", bad_pat_hdr.as_str(), "", "", want_geom, true),
        ("bad_hkv.json", bad_hkv_hdr.as_str(), "", "", want_geom, true),
        ("bad_emb.json", bad_emb_hdr.as_str(), "", "", want_geom, true),
        ("wide_flash.json", wide_hdr.as_str(), "", r#","attn":"flash""#, want_wide, false),
        ("bad_kvdtype.json", ok_hdr.as_str(), "", r#","kv_dtype":"f32""#, want_f32_kv, false),
        (
            "low_budget.json",
            ok_hdr.as_str(),
            r#""memory_budget":"1M","#,
            r#","preload":true,"ctx_size":65536,"slots":4"#,
            "--paged-kv: working set requires ",
            true,
        ),
    ] {
        let cfg_p = dir.join(name);
        let body = format!(
            r#"{{{top}"models":[{{"alias":"mu","path":{},"paged_kv":true{extra}}}]}}"#,
            json::Json::String(path_s.to_string()).to_json()
        );
        std::fs::write(&cfg_p, body).unwrap();
        let (code, stderr) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        assert_eq!(code, Some(2), "--models-config {name}: expected exit 2, got {code:?}, stderr={stderr}");
        if prefix {
            assert!(
                stderr.starts_with(want) && !stderr.contains("Format(") && !stderr.contains("listening on"),
                "--models-config {name}: stderr={stderr:?}"
            );
            if name == "low_budget.json" {
                assert!(stderr.ends_with(" bytes, exceeding admission budget 1048576 bytes"), "{stderr:?}");
            }
        } else {
            assert_eq!(stderr, want, "--models-config {name}: stderr mismatch");
        }
    }

    // 2-entry cumulative Muse preload case in `--models-config`: each entry fits individually
    // under `memory_budget`, while their sum exceeds it and exits `2` before binding.
    let single_total: u64 = {
        let cfg_p = dir.join("low_budget.json");
        let (_, stderr) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        stderr
            .strip_prefix("--paged-kv: working set requires ")
            .and_then(|s| s.split(" bytes, ").next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("expected single working-set byte count in stderr={stderr:?}"))
    };
    let cum_budget = single_total + single_total / 2;
    assert!(cum_budget > single_total && cum_budget < single_total * 2);
    let path_json = json::Json::String(ok_hdr.clone()).to_json();
    let one_fit_cfg = dir.join("cum_one_fits.json");
    std::fs::write(
        &one_fit_cfg,
        format!(
            r#"{{"memory_budget":"{cum_budget}","models":[{{"alias":"mu1","path":{path_json},"paged_kv":true,"preload":true,"ctx_size":65536,"slots":4}}]}}"#
        ),
    )
    .unwrap();
    let loaded_one = rustymetal::serve::load_router_config_file(&one_fit_cfg).unwrap();
    rustymetal::serve::admission::precheck_router_muse_paged_preload(&loaded_one.router, &loaded_one.models)
        .expect("single Muse entry must fit individually under cumulative budget");

    let two_over_cfg = dir.join("cum_two_exceed.json");
    std::fs::write(
        &two_over_cfg,
        format!(
            r#"{{"memory_budget":"{cum_budget}","models":[{{"alias":"mu1","path":{path_json},"paged_kv":true,"preload":true,"ctx_size":65536,"slots":4}},{{"alias":"mu2","path":{path_json},"paged_kv":true,"preload":true,"ctx_size":65536,"slots":4}}]}}"#
        ),
    )
    .unwrap();
    let (code, stderr) = run(&["serve", "--models-config", two_over_cfg.to_str().unwrap()]);
    assert_eq!(code, Some(2), "2-entry cumulative Muse preload must exit 2: {stderr}");
    assert_eq!(
        stderr,
        format!(
            "--paged-kv: working set requires {} bytes, exceeding admission budget {cum_budget} bytes",
            single_total * 2
        ),
        "2-entry cumulative Muse preload stderr mismatch"
    );
    assert!(!stderr.contains("listening on"));
}
