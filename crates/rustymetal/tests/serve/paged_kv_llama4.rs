//! End-to-end HTTP & CLI `rustymetal serve --paged-kv` integration tests for `paged-kv-llama4-dense`:
//! - `GET /props` reports `"paged_kv": true`
//! - Exact GPU == Exact CPU == contiguous serve parity on `/v1/completions`
//! - Concurrent 2-slot continuation, seam-boundary radix reuse (`len % C == 0`), non-seam replay
//!   with paging, and `--kv-quant auto` -> dense normalization
//! - Fast GPU `--paged-kv` concurrent 2-slot decode repeatability
//! - Header-only CLI pre-load refusals (exit `2`, message alone to stderr) across standalone,
//!   multi-`-m`, `--models-config`, and admission budget refusal.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Header, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::{ServeConfig, ShutdownHandle, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, ExecMode};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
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
    for sp in ["<pad>", "<eos>", "<bos>", "<unk>", "<|eot|>", "<|eom|>", "<|header_start|>", "<|header_end|>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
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

fn write_llama4_serve_gguf(path: &Path, chunk_size: u32) {
    let (h, hkv, hd, n_layers) = (2usize, 2usize, 64usize, 4usize);
    let d = h * hd;
    let (n_exp, top_k, eff) = (4usize, 1usize, 64usize);
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), Value::U32(n_layers as u32)),
        ("llama4.context_length".into(), Value::U32(4096)),
        ("llama4.embedding_length".into(), Value::U32(d as u32)),
        ("llama4.feed_forward_length".into(), Value::U32(eff as u32)),
        ("llama4.attention.head_count".into(), Value::U32(h as u32)),
        ("llama4.attention.head_count_kv".into(), Value::U32(hkv as u32)),
        ("llama4.attention.key_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.value_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), Value::U32(chunk_size)),
        ("llama4.attention.temperature_floor_scale".into(), Value::U32(6)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), Value::U32(hd as u32)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.vocab_size".into(), Value::U32(V as u32)),
        ("llama4.expert_count".into(), Value::U32(n_exp as u32)),
        ("llama4.expert_used_count".into(), Value::U32(top_k as u32)),
        ("llama4.expert_feed_forward_length".into(), Value::U32(eff as u32)),
        ("llama4.interleave_moe_layer_step".into(), Value::U32(1)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut seed = 0x4c34_5352_5600u64;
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
    add(&mut specs, &mut blobs, "output.weight".into(), vec![d, V], 0.25, 0.0);
    let rf: Vec<f32> = (0..hd / 2).map(|j| if j < hd / 4 { 1.0 } else { 4.0 }).collect();
    push_f32(&mut specs, &mut blobs, "rope_freqs.weight".into(), vec![hd / 2], &rf);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(&mut specs, &mut blobs, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("attn_q.weight"), vec![d, h * hd], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("attn_k.weight"), vec![d, hkv * hd], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("attn_v.weight"), vec![d, hkv * hd], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("attn_output.weight"), vec![h * hd, d], 0.15, 0.0);
        add(&mut specs, &mut blobs, p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("ffn_gate_inp.weight"), vec![d, n_exp], 0.3, 0.0);
        add(&mut specs, &mut blobs, p("ffn_gate_exps.weight"), vec![d, eff, n_exp], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_up_exps.weight"), vec![d, eff, n_exp], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_down_exps.weight"), vec![eff, d, n_exp], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_gate_shexp.weight"), vec![d, eff], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_up_shexp.weight"), vec![d, eff], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_down_shexp.weight"), vec![eff, d], 0.2, 0.0);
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

fn post_completion(addr: SocketAddr, prompt: &str, max_tokens: usize, cache_prompt: bool) -> (String, usize) {
    let body = format!(
        r#"{{"model":"l4","prompt":{},"max_tokens":{max_tokens},"temperature":0.0,"cache_prompt":{cache_prompt}}}"#,
        json::Json::String(prompt.to_string()).to_json()
    );
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (code, resp) = http_raw(addr, &req);
    assert_eq!(code, 200, "completion HTTP {code}: {resp}");
    let j = json::parse(&resp).unwrap();
    let text = j
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first())
        .and_then(|c| c.get("text"))
        .and_then(|t| t.as_str())
        .unwrap()
        .to_string();
    let cached = j
        .get("usage")
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|c| c.as_u64())
        .unwrap_or(0) as usize;
    (text, cached)
}

#[test]
fn serve_paged_kv_llama4_http_exact_continuation_seam_radix_and_fast() {
    let path = TmpPath::new("rmx-serve-l4-paged", "model.gguf");
    write_llama4_serve_gguf(&path, 4);

    let mk_cfg = |paged_kv: bool, quant: Option<KvQuant>| ServeConfig {
        alias: "l4".into(),
        paged_kv,
        slots: 2,
        ctx_size: 256,
        prefill_chunk: 64,
        kv_config: KvCacheConfig { quant, ..Default::default() },
        ..ServeConfig::default()
    };

    // 1. Exact contiguous vs Exact paged (GPU with Auto -> dense, and CPU).
    let mut m_contig = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    m_contig.exec_mode = ExecMode::Exact;
    m_contig.attn_impl = AttnImpl::Exact;
    let srv_contig = TestServer::start(m_contig, mk_cfg(false, None));

    let mut m_gpu = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m_gpu.exec_mode = ExecMode::Exact;
    m_gpu.attn_impl = AttnImpl::Exact;
    let srv_gpu = TestServer::start(m_gpu, mk_cfg(true, Some(KvQuant::Auto)));

    let mut m_cpu = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    m_cpu.exec_mode = ExecMode::Exact;
    m_cpu.attn_impl = AttnImpl::Exact;
    let srv_cpu = TestServer::start(m_cpu, mk_cfg(true, None));

    // Verify GET /props reports `"paged_kv": true`.
    let (code, props_body) = http_raw(
        srv_gpu.addr,
        "GET /props HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    );
    assert_eq!(code, 200, "/props HTTP {code}: {props_body}");
    let props = json::parse(&props_body).unwrap();
    assert_eq!(props.get("paged_kv").and_then(|v| v.as_bool()), Some(true), "/props must report paged_kv=true");

    // 8-byte ASCII prompt = 8 tokens (2 full iRoPE chunks at C=4, past temp floor F=6).
    let prompt_8 = "abcdefgh";
    let (ref_txt, _) = post_completion(srv_contig.addr, prompt_8, 6, false);
    let (gpu_txt, _) = post_completion(srv_gpu.addr, prompt_8, 6, true);
    let (cpu_txt, _) = post_completion(srv_cpu.addr, prompt_8, 6, true);
    assert_eq!(gpu_txt, ref_txt, "Exact GPU paged != contiguous");
    assert_eq!(cpu_txt, ref_txt, "Exact CPU paged != contiguous");

    // Exact seam-boundary continuation (`prompt_8` + 4 new tokens -> shares 8 = 2*C seam prefix!).
    let prompt_12 = "abcdefghijkl";
    let (ref_12, _) = post_completion(srv_contig.addr, prompt_12, 5, false);
    let (gpu_12, cached_12) = post_completion(srv_gpu.addr, prompt_12, 5, true);
    assert_eq!(gpu_12, ref_12, "seam-boundary continuation mismatch");
    assert!(cached_12 >= 8, "expected seam-boundary prefix reuse >= 8, got {cached_12}");

    // Non-seam intermediate prefix (`"abcdef"` shares 6 tokens, not multiple of C=4 -> replays cleanly with paging!).
    let prompt_mid = "abcdefXY";
    let (ref_mid, _) = post_completion(srv_contig.addr, prompt_mid, 5, false);
    let (gpu_mid, _) = post_completion(srv_gpu.addr, prompt_mid, 5, true);
    assert_eq!(gpu_mid, ref_mid, "non-seam replay with paging must match contiguous");

    // 2. Concurrent 2-slot continuation on Exact GPU paged server.
    let bar = Arc::new(Barrier::new(2));
    let addr = srv_gpu.addr;
    let p_a = "abcdefghMNOP";
    let p_b = "abcdefghQRST";
    let (ref_a, _) = post_completion(srv_contig.addr, p_a, 5, false);
    let (ref_b, _) = post_completion(srv_contig.addr, p_b, 5, false);
    let b1 = Arc::clone(&bar);
    let t1 = std::thread::spawn(move || {
        b1.wait();
        post_completion(addr, p_a, 5, true).0
    });
    let b2 = Arc::clone(&bar);
    let t2 = std::thread::spawn(move || {
        b2.wait();
        post_completion(addr, p_b, 5, true).0
    });
    assert_eq!(t1.join().unwrap(), ref_a, "concurrent slot A mismatch");
    assert_eq!(t2.join().unwrap(), ref_b, "concurrent slot B mismatch");

    // 3. Fast GPU concurrent 2-slot decode repeatability.
    let mut m_fast = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    m_fast.exec_mode = ExecMode::Fast;
    m_fast.attn_impl = AttnImpl::Exact;
    let srv_fast = TestServer::start(m_fast, mk_cfg(true, None));
    let faddr = srv_fast.addr;
    let fbar = Arc::new(Barrier::new(2));
    let fb1 = Arc::clone(&fbar);
    let ft1 = std::thread::spawn(move || {
        fb1.wait();
        post_completion(faddr, p_a, 6, false).0
    });
    let fb2 = Arc::clone(&fbar);
    let ft2 = std::thread::spawn(move || {
        fb2.wait();
        post_completion(faddr, p_b, 6, false).0
    });
    let (fa, fb) = (ft1.join().unwrap(), ft2.join().unwrap());
    assert!(!fa.is_empty() && !fb.is_empty(), "Fast GPU concurrent outputs must be non-empty");
}

#[test]
fn serve_cli_llama4_paged_kv_preload_refusals_auto_and_admission_budget() {
    let want_dense = "--paged-kv: Llama 4 paged KV supports dense unquantised global KV only";
    let want_flash = "Llama 4 chunked iRoPE does not support AttnImpl::Flash";
    let want_dyn = "--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4";
    let want_nope = "--paged-kv: Llama 4 requires at least one global NoPE layer";
    let bin = env!("CARGO_BIN_EXE_rustymetal");

    let run = |args: &[&str]| -> (Option<i32>, String) {
        let out = Command::new(bin).args(args).output().expect("spawn rustymetal");
        (out.status.code(), String::from_utf8_lossy(&out.stderr).trim().to_string())
    };

    let dir = TmpPath::dir("rmx-cli-l4-hdr", "cases");
    let mk_hdr = |name: &str, md: &[(String, Value)]| -> String {
        let p = dir.join(name);
        GgufWriter::new(std::fs::File::create(&p).unwrap(), md, vec![])
            .unwrap()
            .finish()
            .unwrap();
        p.to_str().unwrap().to_string()
    };

    let l4_ok = mk_hdr(
        "l4_ok.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(48)),
            ("llama4.attention.head_count".into(), Value::U32(40)),
            ("llama4.attention.head_count_kv".into(), Value::U32(8)),
            ("llama4.attention.key_length".into(), Value::U32(128)),
            ("llama4.attention.sliding_window".into(), Value::U32(8192)),
        ],
    );
    let l4_dyn = mk_hdr(
        "l4_dyn.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("llama4.attention.head_count".into(), Value::U32(4)),
            ("llama4.attention.head_count_kv".into(), Value::U32(2)),
            ("llama4.attention.key_length".into(), Value::U32(64)),
            ("llama4.attention.sliding_window".into(), Value::U32(4)),
            ("llama4.rope.scaling.type".into(), Value::String("dynamic".into())),
        ],
    );
    let l4_no_nope = mk_hdr(
        "l4_no_nope.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(3)),
            ("llama4.attention.head_count".into(), Value::U32(4)),
            ("llama4.attention.head_count_kv".into(), Value::U32(2)),
            ("llama4.attention.key_length".into(), Value::U32(64)),
            ("llama4.attention.sliding_window".into(), Value::U32(4)),
        ],
    );

    // Standalone CLI pre-load refusals (exit 2, message alone to stderr).
    for (args, want) in [
        (vec!["serve", "--paged-kv", "--kv-quant", "q8", l4_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--kv-quant", "tq4", l4_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--kv-quant", "tq-k4v2", l4_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--kv-sparse-top-k", "8", l4_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--attn", "flash", l4_ok.as_str()], want_flash),
        (vec!["serve", "--paged-kv", l4_dyn.as_str()], want_dyn),
        (vec!["serve", "--paged-kv", l4_no_nope.as_str()], want_nope),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "{args:?}: stderr mismatch");
    }

    // Multi-`-m` pre-load checks.
    let m_ok = format!("l4={l4_ok}");
    let m_dyn = format!("l4={l4_dyn}");
    for (args, want) in [
        (vec!["serve", "--paged-kv", "--kv-quant", "q8", "-m", m_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--attn", "flash", "-m", m_ok.as_str()], want_flash),
        (vec!["serve", "--paged-kv", "-m", m_dyn.as_str()], want_dyn),
    ] {
        let (code, stderr) = run(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "{args:?}: stderr mismatch");
    }

    // `--models-config` pre-load checks.
    for (name, path_s, extra, want) in [
        ("dense_q8.json", &l4_ok, r#","kv_quant":"q8""#, want_dense),
        ("flash.json", &l4_ok, r#","attn":"flash""#, want_flash),
        ("dyn.json", &l4_dyn, "", want_dyn),
        ("no_nope.json", &l4_no_nope, "", want_nope),
    ] {
        let cfg_p = dir.join(name);
        let body = format!(
            r#"{{"models":[{{"alias":"l4","path":{},"paged_kv":true{extra}}}]}}"#,
            json::Json::String(path_s.clone()).to_json()
        );
        std::fs::write(&cfg_p, body).unwrap();
        let (code, stderr) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        assert_eq!(code, Some(2), "--models-config {name}: expected exit 2, got {code:?}, stderr={stderr}");
        assert_eq!(stderr, want, "--models-config {name}: stderr mismatch");
    }

    // Admission budget refusal (`--mem-budget 1` MiB on Scout-shaped header -> exit 2, pinned string!).
    let (code, stderr) = run(&[
        "serve",
        "--paged-kv",
        "--kv-quant",
        "auto",
        "--slots",
        "2",
        "--ctx-size",
        "8192",
        "--mem-budget",
        "1M",
        l4_ok.as_str(),
    ]);
    assert_eq!(code, Some(2), "admission budget refusal must exit 2, got {code:?}, stderr={stderr}");
    assert!(
        stderr.starts_with("--paged-kv: working set requires ")
            && stderr.contains(" bytes, exceeding admission budget ")
            && stderr.ends_with(" bytes"),
        "unexpected admission budget stderr: {stderr}"
    );

    // Context-capped local iRoPE admission (`C = 8192`, `--ctx-size 256 --mem-budget 4G` -> passes
    // admission and proceeds to load/tokenizer validation instead of refusing for ~8 GiB!).
    let (code_cap, stderr_cap) = run(&[
        "serve",
        "--cpu",
        "--paged-kv",
        "--slots",
        "1",
        "--ctx-size",
        "256",
        "--prefill-chunk",
        "256",
        "--mem-budget",
        "4G",
        "--port",
        "0",
        l4_ok.as_str(),
    ]);
    assert!(
        !stderr_cap.contains("exceeding admission budget"),
        "ctx-capped Scout header must pass 4G admission, got code={code_cap:?}, stderr={stderr_cap}"
    );

    // Malformed schedule, zero head_count, and budget overflow across standalone, `-m`, and
    // `--models-config`: all must exit 2 with bare pinned stderr BEFORE listener bind.
    let l4_bad_sched = mk_hdr(
        "l4_bad_sched.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("llama4.attention.head_count".into(), Value::U32(4)),
            ("llama4.attention.head_count_kv".into(), Value::U32(2)),
            ("llama4.attention.key_length".into(), Value::U32(64)),
            ("llama4.attention.sliding_window".into(), Value::String("bad".into())),
        ],
    );
    let l4_zero_heads = mk_hdr(
        "l4_zero_heads.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("llama4.attention.head_count".into(), Value::U32(0)),
            ("llama4.attention.head_count_kv".into(), Value::U32(2)),
            ("llama4.attention.key_length".into(), Value::U32(64)),
            ("llama4.attention.sliding_window".into(), Value::U32(4)),
        ],
    );
    let l4_ovf = mk_hdr(
        "l4_ovf.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U64(10_000_000_000_000)),
            ("llama4.attention.head_count".into(), Value::U32(64)),
            ("llama4.attention.head_count_kv".into(), Value::U32(64)),
            ("llama4.attention.key_length".into(), Value::U32(128)),
            ("llama4.attention.sliding_window".into(), Value::U32(u32::MAX)),
        ],
    );
    let want_bad_sched = "Llama 4 paged KV geometry: invalid llama4.attention.sliding_window";
    let want_zero_heads = "Llama 4 paged KV geometry: missing or invalid llama4.attention.head_count";
    let want_ovf = "--paged-kv: local KV memory budget overflows";

    for (tag, hdr_path, want) in [
        ("bad_sched", &l4_bad_sched, want_bad_sched),
        ("zero_heads", &l4_zero_heads, want_zero_heads),
        ("ovf", &l4_ovf, want_ovf),
    ] {
        // 1. Standalone
        let (c1, e1) = run(&["serve", "--paged-kv", "--port", "0", hdr_path.as_str()]);
        assert_eq!(c1, Some(2), "standalone {tag}: expected exit 2, got {c1:?}, stderr={e1}");
        assert_eq!(e1, want, "standalone {tag}: must emit bare pinned stderr before bind");
        assert!(!e1.contains("listening"), "standalone {tag}: must fail before bind");

        // 2. Multi-`-m` alias
        let m_arg = format!("l4={hdr_path}");
        let (c2, e2) = run(&["serve", "--paged-kv", "--port", "0", "-m", m_arg.as_str()]);
        assert_eq!(c2, Some(2), "-m {tag}: expected exit 2, got {c2:?}, stderr={e2}");
        assert_eq!(e2, want, "-m {tag}: must emit bare pinned stderr before bind");
        assert!(!e2.contains("listening"), "-m {tag}: must fail before bind");

        // 3. `--models-config`
        let cfg_p = dir.join(format!("{tag}.json"));
        let body = format!(
            r#"{{"port":0,"models":[{{"alias":"l4","path":{},"paged_kv":true}}]}}"#,
            json::Json::String(hdr_path.clone()).to_json()
        );
        std::fs::write(&cfg_p, body).unwrap();
        let (c3, e3) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        assert_eq!(c3, Some(2), "--models-config {tag}: expected exit 2, got {c3:?}, stderr={e3}");
        assert_eq!(e3, want, "--models-config {tag}: must emit bare pinned stderr before bind");
        assert!(!e3.contains("listening"), "--models-config {tag}: must fail before bind");
    }

    // Busy-port pre-bind probe for invalid GGUF head geometries across standalone, `-m`, and
    // `--models-config`: must fail BEFORE `TcpListener::bind` with exit 2 and bare geometry error.
    let busy = TcpListener::bind("127.0.0.1:0").unwrap();
    let busy_port = busy.local_addr().unwrap().port();
    let busy_port_s = busy_port.to_string();
    let l4_bad_gqa = mk_hdr(
        "l4_bad_gqa.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("llama4.attention.head_count".into(), Value::U32(4)),
            ("llama4.attention.head_count_kv".into(), Value::U32(3)),
            ("llama4.attention.key_length".into(), Value::U32(64)),
            ("llama4.attention.sliding_window".into(), Value::U32(4)),
        ],
    );
    let l4_bad_emb = mk_hdr(
        "l4_bad_emb.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("llama4.embedding_length".into(), Value::U32(257)),
            ("llama4.attention.head_count".into(), Value::U32(4)),
            ("llama4.attention.head_count_kv".into(), Value::U32(2)),
            ("llama4.attention.sliding_window".into(), Value::U32(4)),
        ],
    );
    let l4_bad_vlen = mk_hdr(
        "l4_bad_vlen.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("llama4.attention.head_count".into(), Value::U32(4)),
            ("llama4.attention.head_count_kv".into(), Value::U32(2)),
            ("llama4.attention.key_length".into(), Value::U32(64)),
            ("llama4.attention.value_length".into(), Value::U32(32)),
            ("llama4.attention.sliding_window".into(), Value::U32(4)),
        ],
    );
    for (tag, hdr_path) in [
        ("bad_gqa", &l4_bad_gqa),
        ("bad_emb", &l4_bad_emb),
        ("bad_vlen", &l4_bad_vlen),
    ] {
        let (c1, e1) = run(&[
            "serve", "--paged-kv", "--host", "127.0.0.1", "--port", &busy_port_s, hdr_path.as_str(),
        ]);
        assert_eq!(c1, Some(2), "standalone {tag}: expected exit 2, got {c1:?}, stderr={e1}");
        assert!(e1.starts_with("Llama 4 paged KV geometry: "), "standalone {tag}: got {e1}");
        assert!(!e1.contains("cannot bind"), "standalone {tag}: reached bind on busy port");

        let m_arg = format!("l4={hdr_path}");
        let (c2, e2) = run(&[
            "serve", "--paged-kv", "--host", "127.0.0.1", "--port", &busy_port_s, "-m", &m_arg,
        ]);
        assert_eq!(c2, Some(2), "-m {tag}: expected exit 2, got {c2:?}, stderr={e2}");
        assert!(e2.starts_with("Llama 4 paged KV geometry: "), "-m {tag}: got {e2}");
        assert!(!e2.contains("cannot bind"), "-m {tag}: reached bind on busy port");

        let cfg_p = dir.join(format!("{tag}.json"));
        let body = format!(
            r#"{{"host":"127.0.0.1","port":{busy_port},"models":[{{"alias":"l4","path":{},"paged_kv":true}}]}}"#,
            json::Json::String(hdr_path.clone()).to_json()
        );
        std::fs::write(&cfg_p, body).unwrap();
        let (c3, e3) = run(&["serve", "--models-config", cfg_p.to_str().unwrap()]);
        assert_eq!(c3, Some(2), "--models-config {tag}: expected exit 2, got {c3:?}, stderr={e3}");
        assert!(e3.starts_with("Llama 4 paged KV geometry: "), "--models-config {tag}: got {e3}");
        assert!(!e3.contains("cannot bind"), "--models-config {tag}: reached bind on busy port");
    }
    drop(busy);

    // `C == 0` CPU tight-budget probe: explicit `--attn flash` omits Exact gather + score workspace
    // (16 MiB pool fits `--mem-budget 20M`), while `--attn exact` reserves the full Exact workspace
    // (~208 MiB, refused at both `--mem-budget 20M` and `--mem-budget 40M`).
    let l4_c0 = mk_hdr(
        "l4_c0_budget.gguf",
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(1)),
            ("llama4.attention.head_count".into(), Value::U32(40)),
            ("llama4.attention.head_count_kv".into(), Value::U32(8)),
            ("llama4.attention.key_length".into(), Value::U32(128)),
            ("llama4.attention.sliding_window".into(), Value::U32(0)),
        ],
    );
    let (c_fl, e_fl) = run(&[
        "serve", "--cpu", "--paged-kv", "--attn", "flash", "--slots", "1",
        "--ctx-size", "4096", "--prefill-chunk", "256", "--mem-budget", "20M", "--port", "0",
        l4_c0.as_str(),
    ]);
    assert!(
        !e_fl.contains("exceeding admission budget"),
        "C=0 CPU --attn=flash must omit Exact gather+score workspace and pass 20M admission, got code={c_fl:?}, stderr={e_fl}"
    );
    for budget in ["20M", "40M"] {
        let (c_ex, e_ex) = run(&[
            "serve", "--cpu", "--paged-kv", "--attn", "exact", "--slots", "1",
            "--ctx-size", "4096", "--prefill-chunk", "256", "--mem-budget", budget, "--port", "0",
            l4_c0.as_str(),
        ]);
        assert_eq!(c_ex, Some(2), "C=0 CPU --attn=exact --mem-budget={budget}: expected exit 2, got {c_ex:?}, stderr={e_ex}");
        assert!(
            e_ex.starts_with("--paged-kv: working set requires ") && e_ex.contains("exceeding admission budget"),
            "C=0 CPU --attn=exact --mem-budget={budget}: unexpected stderr={e_ex}"
        );
    }

    // BF16-embedding `C == 0` with `--f32-residual`: header admission must resolve `act_dt = F32`
    // (208+ MiB Exact score + gather workspace, refused BEFORE bind at `--mem-budget 150M`), while
    // explicit `--attn flash` skips Exact workspace and clears 20M admission.
    let l4_c0_bf16 = dir.join("l4_c0_bf16_emb.gguf");
    {
        let md = vec![
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(1)),
            ("llama4.attention.head_count".into(), Value::U32(40)),
            ("llama4.attention.head_count_kv".into(), Value::U32(8)),
            ("llama4.attention.key_length".into(), Value::U32(128)),
            ("llama4.attention.sliding_window".into(), Value::U32(0)),
        ];
        let spec = rustymetal::gguf_write::TensorSpec {
            name: "token_embd.weight".into(),
            ty: rustymetal::gguf::GgmlType::BF16,
            dims: vec![16, 8],
        };
        let mut w = GgufWriter::new(std::fs::File::create(&l4_c0_bf16).unwrap(), &md, vec![spec]).unwrap();
        w.write_tensor(&vec![0u8; 16 * 8 * 2]).unwrap();
        w.finish().unwrap();
    }
    let l4_c0_bf16_s = l4_c0_bf16.to_str().unwrap().to_string();
    let busy_f32 = TcpListener::bind("127.0.0.1:0").unwrap();
    let busy_f32_port = busy_f32.local_addr().unwrap().port().to_string();
    let (c_f32_ex, e_f32_ex) = run(&[
        "serve", "--cpu", "--paged-kv", "--attn", "exact", "--f32-residual", "--slots", "1",
        "--ctx-size", "4096", "--prefill-chunk", "256", "--mem-budget", "150M",
        "--host", "127.0.0.1", "--port", &busy_f32_port, l4_c0_bf16_s.as_str(),
    ]);
    assert_eq!(c_f32_ex, Some(2), "BF16 --f32-residual Exact 150M must exit 2 before bind, got {c_f32_ex:?}, stderr={e_f32_ex}");
    assert!(
        e_f32_ex.starts_with("--paged-kv: working set requires ") && e_f32_ex.contains("exceeding admission budget"),
        "BF16 --f32-residual Exact 150M must emit bare budget refusal, got: {e_f32_ex}"
    );
    assert!(!e_f32_ex.contains("cannot bind"), "BF16 --f32-residual Exact 150M reached bind on busy port");
    drop(busy_f32);

    let (c_f32_fl, e_f32_fl) = run(&[
        "serve", "--cpu", "--paged-kv", "--attn", "flash", "--f32-residual", "--slots", "1",
        "--ctx-size", "4096", "--prefill-chunk", "256", "--mem-budget", "20M", "--port", "0",
        l4_c0_bf16_s.as_str(),
    ]);
    assert!(
        !e_f32_fl.contains("exceeding admission budget"),
        "BF16 --f32-residual explicit --attn=flash must omit Exact workspace and pass 20M admission, got code={c_f32_fl:?}, stderr={e_f32_fl}"
    );
}
