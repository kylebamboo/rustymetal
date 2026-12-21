#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Prefill-scratch contention: `--prefill-time-budget-ms` / `prefill_time_budget_ms` validation
//! (CLI exit 2 refusals and JSON), 0-ULP exact logits across the prefill-chunk ladder, and the
//! router's decode+prefill scratch retention with idle release.

#[path = "support/tmp_path.rs"]
mod tmp_path;

#[allow(dead_code)]
#[path = "lora_serve/common.rs"]
mod common;

use common::{D, F, V, temp_dir, tiny_model_sized, tokenizer};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::serve::{
    ModelEntryConfig, PersistConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig,
    check_models_config_cli_flags, parse_router_config_json, serve_router_preloaded,
};
use rustymetal::{AttnImpl, Device, Error, ExecMode};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The allocator cache is process-wide: GPU-allocating tests here run one at a time.
static GPU_SERIAL: Mutex<()> = Mutex::new(());

/// Run `rustymetal serve ARGS` (killed after 60 s) and return `(exit code, stderr)`.
fn serve_cli(args: &[&str]) -> (Option<i32>, String) {
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .arg("serve")
        .args(args)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if t0.elapsed() > Duration::from_secs(60) {
            child.kill().unwrap();
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = child.wait_with_output().unwrap();
    (out.status.code(), String::from_utf8_lossy(&out.stderr).into_owned())
}

const PINNED_ZERO: &str = "--prefill-time-budget-ms must be >= 1";

#[test]
fn cli_refuses_zero_and_invalid_prefill_time_budget_ms_with_exit_2() {
    // Inline and separate zero: the pinned message, stderr, exit 2.
    for args in [
        vec!["--prefill-time-budget-ms", "0", "-m", "a=/nonexistent/a.gguf"],
        vec!["--prefill-time-budget-ms=0", "-m", "a=/nonexistent/a.gguf"],
    ] {
        let (code, err) = serve_cli(&args);
        assert_eq!(code, Some(2), "{args:?}: {err}");
        assert!(err.contains(&format!("--prefill-time-budget-ms: {PINNED_ZERO}")), "{args:?}: {err}");
    }
    // Non-integer values (negative, text, fractional) and a bare flag.
    for bad in ["-3", "abc", "1.5"] {
        let (code, err) = serve_cli(&["--prefill-time-budget-ms", bad, "-m", "a=/nonexistent/a.gguf"]);
        assert_eq!(code, Some(2), "{bad}: {err}");
        assert!(
            err.contains(&format!("--prefill-time-budget-ms: expected a positive integer, got {bad:?}")),
            "{bad}: {err}"
        );
    }
    let (code, err) = serve_cli(&["--prefill-time-budget-ms"]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("--prefill-time-budget-ms needs a value"), "{err}");
}

#[test]
fn json_zero_budget_is_refused_and_positive_budget_is_accepted() {
    // Absent -> None; positive integer -> Some(40); zero -> pinned InvalidArgument.
    let models = r#""models": [ { "alias": "a", "path": "/tmp/a.gguf" } ]"#;
    let cfg = parse_router_config_json(&format!("{{ {models} }}")).unwrap();
    assert_eq!(cfg.router.prefill_time_budget_ms, None);
    assert!(cfg.router.validate().is_ok());
    let cfg = parse_router_config_json(&format!(r#"{{ "prefill_time_budget_ms": 40, {models} }}"#)).unwrap();
    assert_eq!(cfg.router.prefill_time_budget_ms, Some(40));
    assert!(cfg.router.validate().is_ok());
    let zero = format!(r#"{{ "prefill_time_budget_ms": 0, {models} }}"#);
    let err = parse_router_config_json(&zero).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == PINNED_ZERO), "{err:?}");
    for bad in ["-1", "1.5", "\"40\""] {
        let text = format!(r#"{{ "prefill_time_budget_ms": {bad}, {models} }}"#);
        assert!(parse_router_config_json(&text).is_err(), "{bad} must be refused");
    }
    // RouterConfig::validate rejects Some(0) with the same pinned message; Some(1) and None pass.
    let err = RouterConfig { prefill_time_budget_ms: Some(0), ..RouterConfig::default() }.validate().unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == PINNED_ZERO), "{err:?}");
    assert!(RouterConfig { prefill_time_budget_ms: Some(1), ..RouterConfig::default() }.validate().is_ok());
    assert!(RouterConfig::default().prefill_time_budget_ms.is_none());
}

#[test]
fn models_config_zero_budget_exits_2_and_flag_is_allowed() {
    assert!(check_models_config_cli_flags(["--models-config", "--prefill-time-budget-ms"]).is_ok());
    let dir = temp_dir("prefill-budget-cli");
    let zero = dir.join("zero.json");
    std::fs::write(
        &zero,
        r#"{ "prefill_time_budget_ms": 0, "models": [ { "alias": "a", "path": "/nonexistent/a.gguf" } ] }"#,
    )
    .unwrap();
    let (code, err) = serve_cli(&["--models-config", zero.to_str().unwrap(), "--port", "0"]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains(PINNED_ZERO), "{err}");

    // The flag itself is allowed alongside --models-config: a missing file is a read error (the
    // flag was not refused).
    let missing = dir.join("missing.json");
    let (code, err) = serve_cli(&["--models-config", missing.to_str().unwrap(), "--port", "0", "--prefill-time-budget-ms", "40"]);
    assert_ne!(code, Some(2), "{err}");
    assert!(err.contains("read --models-config") && !err.contains("refusing"), "{err}");
}

#[test]
fn exact_logits_are_bit_identical_across_prefill_chunk_ladder() {
    let _g = GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut model = tiny_model_sized(Device::Gpu, D, F, 0x5EED_CAFE_1234_5678);
    model.exec_mode = ExecMode::Exact;
    model.attn_impl = AttnImpl::Exact;
    let prompt: Vec<u32> = (0..600u32).map(|i| (i * 7 + 3) % (V as u32)).collect();
    let run = |chunk: usize| -> Vec<u32> {
        let mut cache = model.new_cache_with(KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() }).unwrap();
        model.forward(&prompt, &mut cache, true).unwrap().to_bits().unwrap()
    };
    let reference = run(2048);
    assert!(reference.iter().all(|&b| f32::from_bits(b).is_finite()), "non-finite logits");
    for chunk in [64, 128, 256, 512, 1024, 2048] {
        assert_eq!(run(chunk), reference, "exact logits drifted at prefill_chunk {chunk}");
    }
}

fn entry(alias: &str, chunk: usize, ctx: usize) -> ModelEntryConfig {
    let serve = ServeConfig {
        slots: 1,
        ctx_size: ctx,
        prefill_chunk: chunk,
        default_max_tokens: 8,
        alias: alias.into(),
        reasoning_split: false,
        persist: PersistConfig::default(),
        ..ServeConfig::default()
    };
    let mut e = ModelEntryConfig::from_serve(alias, None, serve);
    e.exec_mode = ExecMode::Exact;
    e.attn_impl = AttnImpl::Exact;
    e.device = Device::Gpu;
    e
}

fn preloaded(alias: &str, seed: u64, chunk: usize, ctx: usize) -> PreloadedModel {
    let mut model = tiny_model_sized(Device::Gpu, D, F, seed);
    model.exec_mode = ExecMode::Exact;
    model.attn_impl = AttnImpl::Exact;
    PreloadedModel { cfg: entry(alias, chunk, ctx), model, draft: None, tok: tokenizer() }
}

fn spawn(
    rcfg: RouterConfig, pre: Vec<PreloadedModel>, extra: Vec<ModelEntryConfig>,
) -> (RouterShutdownHandle, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let (_, res) = serve_router_preloaded(listener, rcfg, pre, extra, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

fn stop(h: RouterShutdownHandle, jh: std::thread::JoinHandle<()>) {
    h.shutdown();
    jh.join().unwrap();
}

fn complete(addr: SocketAddr, model: &str, prompt: &str, max_tokens: usize) -> (u16, String) {
    let body = format!(
        r#"{{"model":"{model}","prompt":"{prompt}","max_tokens":{max_tokens},"temperature":0,"cache_prompt":false}}"#
    );
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    write!(
        s,
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
    let code = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, payload.to_string())
}

/// Decode on model `a` interleaved with a long exact prefill on model `b`: the resident prefill
/// scratch stays allocated while `b` has prefill pending, and is released once the router idles.
/// The pool cap is held at 256 KiB so that any `cached_bytes()` above it is the prefill scratch.
#[test]
fn router_retains_prefill_scratch_during_decode_and_releases_on_idle() {
    let _g = GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let saved_cap = rustymetal::alloc::max_cached_bytes();
    let cap = 256 << 10;
    rustymetal::alloc::set_max_cached_bytes(cap);
    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::cached_bytes(), 0);
    let (chunk, prompt_tokens) = (64usize, 3000usize);
    let models = || vec![preloaded("a", 0xA11CE, chunk, 4096), preloaded("b", 0xB0B, chunk, 4096)];
    let (h, jh) = spawn(RouterConfig::default(), models(), vec![]);
    let addr = h.local_addr();
    let prompt = "a".repeat(prompt_tokens);
    let stop_poll = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observed = Arc::new(Mutex::new((0usize, 0usize, 0usize)));
    let poller = {
        let observed = Arc::clone(&observed);
        let stop_poll = Arc::clone(&stop_poll);
        std::thread::spawn(move || {
            // `max_run` counts the longest streak of consecutive samples above the pool cap.
            // Without the pin the scratch is only above the cap for a single gap sample between
            // Phase 2 parking it and the next Phase 1 decode clearing it (`max_run == 1`); with
            // the pin it stays parked across the whole Phase 1 decode pass.
            let (mut max, mut above_cap, mut run, mut max_run) = (0usize, 0usize, 0usize, 0usize);
            while !stop_poll.load(std::sync::atomic::Ordering::Relaxed) {
                let c = rustymetal::alloc::cached_bytes();
                max = max.max(c);
                if c > cap {
                    above_cap += 1;
                    run += 1;
                    max_run = max_run.max(run);
                } else {
                    run = 0;
                }
                std::thread::sleep(Duration::from_micros(200));
            }
            *observed.lock().unwrap() = (max, max_run, above_cap);
        })
    };
    let decode = std::thread::spawn(move || complete(addr, "a", "hi", 600));
    std::thread::sleep(Duration::from_millis(5));
    let prefill = std::thread::spawn(move || complete(addr, "b", &prompt, 1));
    let (code_a, body_a) = decode.join().unwrap();
    let (code_b, body_b) = prefill.join().unwrap();
    assert_eq!(code_a, 200, "{body_a}");
    assert_eq!(code_b, 200, "{body_b}");
    stop_poll.store(true, std::sync::atomic::Ordering::Relaxed);
    poller.join().unwrap();
    let (contended_max, max_run, samples_above_cap) = *observed.lock().unwrap();

    // After both requests finish the router is idle and releases the scratch (back to pool-only).
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut idle_after = rustymetal::alloc::cached_bytes();
    while Instant::now() < deadline && idle_after > cap {
        std::thread::sleep(Duration::from_millis(5));
        idle_after = rustymetal::alloc::cached_bytes();
    }
    stop(h, jh);
    rustymetal::alloc::set_max_cached_bytes(saved_cap);
    assert!(
        max_run >= 4 && contended_max >= 512 << 10 && samples_above_cap >= 10,
        "prefill scratch not retained during decode+prefill: max cached {contended_max} bytes, longest run above the {cap}-byte pool cap {max_run} samples ({samples_above_cap} total)"
    );
    assert!(
        idle_after <= cap,
        "prefill scratch not released on idle: cached {idle_after} bytes (pool cap {cap}, contended max {contended_max})"
    );
}
