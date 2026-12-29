//! Public entry-point coverage for dense Exact and Fast Nemotron-H paged serving.

#[path = "../support/paged_nemotron_h.rs"]
mod fixture;

use crate::agentic::http_raw;
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, Gguf, Value};
use rustymetal::gguf_write::GgufWriter;
use rustymetal::json::{self, Json};
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::{AttnImpl, Device, Dtype, ExecMode};
use std::fs::File;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const DENSE_ONLY: &str = "--paged-kv: Nemotron-H Mamba2 requires dense unquantised KV";
const RECURRENT: &str = "paged_kv: model has recurrent state; paged KV is not supported";
const SPILL_REQUIRES_SEALED: &str =
    "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV quantization (tq4, tq-k4v2, or tq-k3v2 on Fast GPU)";

fn write_header(path: &Path, arch: &str, block_count: u32, kv_heads: Vec<u32>) {
    let key = |name| format!("{arch}.{name}");
    let mut metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (key("block_count"), Value::U32(block_count)),
        (key("embedding_length"), Value::U32(32)),
        (key("attention.head_count"), Value::U32(4)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv_heads.clone()))),
        (key("attention.key_length"), Value::U32(8)),
        (key("attention.value_length"), Value::U32(8)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("feed_forward_length"), Value::Array(ArrayValue::U32(vec![0; kv_heads.len()]))),
        (key("ssm.inner_size"), Value::U32(32)),
        (key("ssm.time_step_rank"), Value::U32(4)),
        (key("ssm.state_size"), Value::U32(16)),
        (key("ssm.group_count"), Value::U32(2)),
        (key("ssm.conv_kernel"), Value::U32(4)),
        (key("vocab_size"), Value::U32(264)),
    ];
    if arch == "nemotron_h_moe" {
        metadata.push((key("expert_count"), Value::U32(4)));
        metadata.push((key("expert_used_count"), Value::U32(2)));
    }
    // A valid header with no weights proves that compatibility wins over loading.
    GgufWriter::new(File::create(path).unwrap(), &metadata, vec![]).unwrap().finish().unwrap();
}

fn assert_cli_refusal(args: &[&str], expected: &str) {
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal")).arg("serve").args(args).output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{args:?}: {stderr}");
    assert_eq!(stderr.trim(), expected, "{args:?}");
}

#[test]
fn nemotron_paged_refuses_incompatible_requests_before_weights() {
    let dir = TmpPath::dir("rmx-cli-nemotron-paged", "cases");
    let spill_dir = dir.join("spill");
    let spill_str = spill_dir.to_str().unwrap();
    for arch in ["nemotron_h", "nemotron_h_moe"] {
        let hybrid = dir.join(format!("{arch}.gguf"));
        write_header(&hybrid, arch, 2, vec![0, 2]);
        let path = hybrid.to_str().unwrap();
        let alias = format!("nh={path}");
        assert_cli_refusal(
            &["--paged-kv", "--fast", "--low-mem", "-m", path],
            "--paged-kv cannot be combined with --low-mem",
        );
        for args in [
            vec!["--paged-kv", "--fast", "--kv-quant", "q8", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "tq4", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "tq-k8v4", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "tq-k4v2", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "tq-k3v2", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "auto", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-sparse-top-k", "8", "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-spill-dir", spill_str, "-m", path],
            vec!["--paged-kv", "--fast", "--kv-quant", "tq4", "-m", &alias],
            vec!["--paged-kv", "--cpu", "--kv-quant", "q8", "-m", path],
            vec!["--paged-kv", "--cpu", "--kv-quant", "tq4", "-m", path],
            vec!["--paged-kv", "--cpu", "--kv-sparse-top-k", "8", "-m", path],
        ] {
            assert_cli_refusal(&args, DENSE_ONLY);
        }
        let cli_spill = format!("invalid argument: {SPILL_REQUIRES_SEALED}");
        assert_cli_refusal(&["--paged-kv", "--fast", "--kv-spill-dir", spill_str, "-m", path], &cli_spill);
        assert_cli_refusal(&["--paged-kv", "--fast", "--kv-gpu-pages", "16", "-m", path], &cli_spill);

        let json_path = Json::String(path.into()).to_json();
        let json_spill = Json::String(spill_str.into()).to_json();
        // Fast GPU dense Nemotron-H router config is admitted (default exec_mode = Fast on GPU).
        let ok_json = format!(r#"{{"models":[{{"alias":"nh","path":{json_path},"paged_kv":true}}]}}"#);
        let parsed = rustymetal::serve::config::parse_router_config_json(&ok_json).unwrap();
        assert_eq!(parsed.models[0].exec_mode, ExecMode::Fast);
        assert!(parsed.models[0].serve.paged_kv);

        // Router config refuses quantised/sealed/sparse/spill Nemotron-H before weight load.
        for (name, extra, expected) in [
            ("tq4", r#","kv_quant":"tq4""#, DENSE_ONLY),
            ("sealed", r#","kv_quant":"tq-k4v2""#, DENSE_ONLY),
            ("sparse", r#","kv_sparse_top_k":8"#, DENSE_ONLY),
            ("spill", &format!(r#","kv_spill_dir":{json_spill}"#), SPILL_REQUIRES_SEALED),
        ] {
            let config = dir.join(format!("{arch}-{name}.json"));
            std::fs::write(
                &config,
                format!(r#"{{"models":[{{"alias":"nh","path":{json_path},"paged_kv":true{extra}}}]}}"#),
            ).unwrap();
            assert_cli_refusal(&["--models-config", config.to_str().unwrap()], expected);
        }

        let pure_mamba = dir.join(format!("{arch}-mamba.gguf"));
        write_header(&pure_mamba, arch, 2, vec![0, 0]);
        for flag in ["--cpu", "--fast"] {
            assert_cli_refusal(&["--paged-kv", flag, "-m", pure_mamba.to_str().unwrap()], RECURRENT);
            assert_cli_refusal(
                &["--paged-kv", flag, "--kv-quant", "tq4", "-m", pure_mamba.to_str().unwrap()],
                RECURRENT,
            );
        }
    }
}

#[test]
fn nemotron_paged_router_refuses_oversized_layer_metadata_before_weights() {
    let dir = TmpPath::dir("rmx-router-nemotron-paged", "malformed");
    let model = dir.join("malformed.gguf");
    write_header(&model, "nemotron_h", 1_000_000_000, vec![0, 2]);
    let cfg = dir.join("models.json");
    let path = Json::String(model.to_string_lossy().into_owned()).to_json();
    std::fs::write(&cfg, format!(r#"{{"models":[{{"alias":"nh","path":{path},"cpu":true,"paged_kv":true}}]}}"#)).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .arg("serve").arg("--models-config").arg(&cfg).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("block_count"), "{stderr}");
}

#[test]
fn nemotron_paged_cli_checks_resident_budget_before_startup() {
    let path = TmpPath::new("rmx-nemotron-paged-memory", "budget.gguf");
    fixture::write_paged_nemotron_fixture(&path, false, Dtype::F32).unwrap();
    for (ctx, expected) in [
        ("32768".to_owned(), "exceeding admission budget 1048576 bytes"),
        (usize::MAX.to_string(), "Nemotron-H paged memory budget overflows"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(["serve", "--paged-kv", "--cpu", "--offload", "none", "--mem-budget", "1M",
                "--ctx-size", &ctx, "--slots", "2", "--port", "0", "-m"])
            .arg(&*path).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{ctx}: {stderr}");
        assert!(stderr.contains(expected), "{ctx}: {stderr}");
        assert!(!stderr.contains("loaded "), "{ctx}: {stderr}");
    }
}

#[test]
fn nemotron_paged_cli_auto_slots_stays_within_the_user_budget() {
    use rustymetal::kvcache::{KvCacheConfig, PagedKvPool};
    use rustymetal::serve::paged::{paged_raw_bytes, paged_slot_geometry};

    let dir = TmpPath::dir("rmx-nemotron-paged-memory", "auto");
    let path = dir.join("auto.gguf");
    fixture::write_paged_nemotron_fixture(&path, true, Dtype::F32).unwrap();
    let gguf = Gguf::open(&path, Device::Cpu).unwrap();
    let model = gguf.load_model().unwrap();
    let kv = KvCacheConfig { prefill_chunk: Some(23), ..KvCacheConfig::default() };
    let (blocks, block_size) = paged_slot_geometry(32768, None);
    let total = |slots| {
        model.weight_bytes() + paged_raw_bytes(&model, &kv, slots, None)
            + PagedKvPool::estimate_bucketed_bytes_for_model(&model, blocks * slots, block_size, &kv)
    };
    const MIB: usize = 1 << 20;
    let budget = total(1).div_ceil(MIB);
    assert!(budget * MIB < total(2), "the cap must admit exactly one slot");
    let log = dir.join("server.log");
    let mut child = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["serve", "--paged-kv", "--cpu", "--offload", "none", "--no-tune-profile",
            "--ctx-size", "32768", "--prefill-chunk", "23", "--slots", "auto",
            "--host", "127.0.0.1", "--port", "0", "--mem-budget-mib"])
        .arg(budget.to_string()).arg("-m").arg(&path)
        .stdout(Stdio::null()).stderr(File::create(&log).unwrap()).spawn().unwrap();
    let until = Instant::now() + Duration::from_secs(15);
    let output = loop {
        let output = std::fs::read_to_string(&log).unwrap();
        if output.contains("listening on") || child.try_wait().unwrap().is_some() || Instant::now() >= until {
            break output;
        }
        std::thread::sleep(Duration::from_millis(25));
    };
    if child.try_wait().unwrap().is_none() {
        child.kill().unwrap();
    }
    child.wait().unwrap();
    assert!(output.contains("--slots auto -> 1 (") && output.contains("listening on"), "{output}");
}

fn assert_paging_mode(addr: SocketAddr, paged: bool) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    write!(stream, "GET /props HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (header, body) = response.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with("HTTP/1.1 200 "), "{response}");
    assert_eq!(json::parse(body).unwrap().get("paged_kv").and_then(Json::as_bool), Some(paged));
}

fn completion(addr: SocketAddr, prompt: &str, prefix: Option<usize>) -> (Json, u64) {
    let prompt = Json::String(prompt.into()).to_json();
    let cache = match prefix {
        Some(tokens) => format!(r#","cache_prompt":true,"cache_prefix_tokens":{tokens}"#),
        None => r#","cache_prompt":false"#.to_owned(),
    };
    let (status, body) = http_raw(
        addr,
        "/v1/completions",
        &format!(r#"{{"prompt":{prompt},"max_tokens":3,"temperature":0,"logprobs":1{cache}}}"#),
    );
    assert_eq!(status, 200, "{body}");
    let response = json::parse(&body).unwrap();
    let cached = response.get("usage").and_then(|usage| usage.get("prompt_tokens_details"))
        .and_then(|details| details.get("cached_tokens")).and_then(Json::as_u64).unwrap_or(0);
    let choice = response.get("choices").and_then(Json::as_array).unwrap()[0].clone();
    (choice, cached)
}

fn run_nemotron_requests_mode(
    path: &Path, paged: bool, device: Device, mode: ExecMode, attn: AttnImpl,
) -> (Json, u64, Json, u64) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let gguf = Gguf::open(path, device).unwrap();
    let tokenizer = rustymetal::tokenizer::Tokenizer::from_gguf_header(gguf.header()).unwrap();
    let prefix = "The common Nemotron test prefix before the final branches.";
    let prefix_ids = tokenizer.encode(prefix, false).unwrap();
    let prompt = format!("{prefix} Yellow branch.");
    assert!(tokenizer.encode(&prompt, false).unwrap().starts_with(&prefix_ids));
    let divergent = "The separate Nemotron test prefix with a different branch.";
    let mut model = gguf.load_model().unwrap();
    model.attn_impl = attn;
    model.exec_mode = mode;
    let cfg = ServeConfig {
        paged_kv: paged,
        ctx_size: 128,
        slots: 2,
        prefill_chunk: 23,
        ..ServeConfig::default()
    };
    let (tx, rx) = mpsc::channel();
    let thread = std::thread::spawn(move || serve_with_listener(listener, &model, &tokenizer, cfg, Some(tx)));
    let shutdown = rx.recv_timeout(Duration::from_secs(15)).expect("Nemotron-H HTTP startup");
    let outcome = std::panic::catch_unwind(|| {
        assert_paging_mode(addr, paged);
        if paged {
            let prime = format!("{prefix} Green branch.");
            completion(addr, &prime, Some(prefix_ids.len()));
        }
        let (result, reused) = completion(addr, &prompt, paged.then_some(prefix_ids.len()));
        if paged {
            assert_eq!(reused, prefix_ids.len() as u64);
        }
        let (other, other_reused) = completion(addr, divergent, paged.then_some(prefix_ids.len() / 2));
        (result, reused, other, other_reused)
    });
    shutdown.shutdown();
    thread.join().unwrap().unwrap().1.unwrap();
    outcome.unwrap()
}

fn run_nemotron_requests(path: &Path, paged: bool) -> (Json, u64, Json, u64) {
    run_nemotron_requests_mode(path, paged, Device::Cpu, ExecMode::Exact, AttnImpl::Exact)
}

#[test]
fn nemotron_paged_http_reuses_exact_anchor_and_replays_divergent_prefix() {
    let dir = TmpPath::dir("rmx-serve-nemotron-paged", "fixtures");
    for moe in [false, true] {
        let model = dir.join(if moe { "moe.gguf" } else { "dense.gguf" });
        fixture::write_paged_nemotron_fixture(&model, moe, Dtype::F32).unwrap();
        let (contiguous, no_reuse, contiguous_divergent, no_divergent_reuse) = run_nemotron_requests(&model, false);
        let (paged, reused, paged_divergent, divergent_reuse) = run_nemotron_requests(&model, true);
        assert_eq!(paged, contiguous);
        assert_eq!(paged_divergent, contiguous_divergent);
        assert!(reused > no_reuse);
        assert_eq!(divergent_reuse, no_divergent_reuse);
    }
}

#[test]
fn nemotron_paged_fast_http_reuses_exact_anchor_and_repeats_deterministically() {
    let dir = TmpPath::dir("rmx-serve-nemotron-paged-fast", "fixtures");
    for moe in [false, true] {
        let model = dir.join(if moe { "moe-fast.gguf" } else { "dense-fast.gguf" });
        fixture::write_paged_nemotron_fixture(&model, moe, Dtype::BF16).unwrap();
        let (run1, reused1, div1, div_reused1) =
            run_nemotron_requests_mode(&model, true, Device::Gpu, ExecMode::Fast, AttnImpl::Flash);
        let (run2, reused2, div2, div_reused2) =
            run_nemotron_requests_mode(&model, true, Device::Gpu, ExecMode::Fast, AttnImpl::Flash);
        assert_eq!(run1, run2, "moe={moe}: Fast GPU paged HTTP completion must repeat identically");
        assert_eq!(div1, div2, "moe={moe}: Fast GPU paged HTTP divergent completion must repeat identically");
        assert!(reused1 > 0 && reused1 == reused2);
        assert_eq!(div_reused1, 0);
        assert_eq!(div_reused2, 0);
    }
}
