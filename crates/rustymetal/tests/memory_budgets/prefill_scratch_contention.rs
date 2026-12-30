#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Prefill-scratch contention: `--prefill-time-budget-ms` / `prefill_time_budget_ms` validation
//! (CLI exit 2 refusals and JSON), 0-ULP exact logits across the prefill-chunk ladder, and the
//! router's decode+prefill scratch retention with idle release.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

#[allow(dead_code)]
#[path = "../lora_extra/serve/common.rs"]
mod common;

use common::{D, F, V, temp_dir, tiny_model_sized, tokenizer};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::random::SamplerChainParams;
use rustymetal::serve::chat::ThoughtProtocol;
use rustymetal::serve::engine::GenerationJob;
use rustymetal::serve::logprobs::SampleExt;
use rustymetal::serve::{
    AdapterSetKey, ModelEntryConfig, PersistConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig,
    check_models_config_cli_flags, parse_router_config_json, serve_router_blocking, serve_router_preloaded,
};
use rustymetal::{AttnImpl, Device, Error, ExecMode};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
const PINNED_SINGLE_MODEL: &str =
    "--prefill-time-budget-ms requires multi-model router mode (-m ALIAS=PATH, multiple -m, or --models-config)";

#[test]
fn cli_refuses_zero_and_invalid_prefill_time_budget_ms_with_exit_2() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
fn cli_refuses_prefill_time_budget_ms_in_single_model_mode_and_validates_pre_bind() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for args in [
        vec!["--prefill-time-budget-ms", "40", "--port", "0", "/nonexistent/single.gguf"],
        vec!["--prefill-time-budget-ms=40", "--port", "0", "-m", "/nonexistent/single.gguf"],
    ] {
        let (code, err) = serve_cli(&args);
        assert!(code.is_some_and(|c| c != 0), "{args:?}: expected non-zero exit, got {code:?}: {err}");
        assert!(err.contains(PINNED_SINGLE_MODEL), "{args:?}: {err}");
        assert!(!err.contains("cannot bind"), "{args:?}: must refuse pre-bind: {err}");
    }
    // serve_router_blocking validates RouterConfig before attempting TcpListener::bind.
    let bad_cfg = RouterConfig {
        host: "invalid.host:bad".into(),
        prefill_time_budget_ms: Some(0),
        ..RouterConfig::default()
    };
    let err = serve_router_blocking(bad_cfg, vec![entry("a", 64, 128)]).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == PINNED_ZERO), "{err:?}");
}

#[test]
fn exact_logits_are_bit_identical_across_prefill_chunk_ladder() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let saved_cap = rustymetal::alloc::max_cached_bytes();
    let cap = 256 << 10;
    rustymetal::alloc::set_max_cached_bytes(cap);
    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::cached_bytes(), 0);
    // At `chunk = 32` on the 2-head bf16 fixture, `score_bytes` grows by `4 KiB` (`PAGE_SIZE / 4`)
    // per chunk, so 3 of every 4 chunks reuse the resident 16 KiB-aligned scratch (`allocs = 32,
    // reuses = 93`, peak scratch `512 KiB`) unless sibling Phase-1 decode clears the slot.
    let (chunk, prompt_tokens) = (32usize, 4000usize);
    let models = || vec![preloaded("a", 0xA11CE, chunk, 4096), preloaded("b", 0xB0B, chunk, 4096)];
    let (h, jh) = spawn(RouterConfig::default(), models(), vec![]);
    let addr = h.local_addr();
    let sched_a = h.router().get_handle("a").unwrap().loaded().unwrap().sched;
    let peak_cached = Arc::new(AtomicUsize::new(0));
    {
        let peak_cached = Arc::clone(&peak_cached);
        h.router().set_step_hook(Arc::new(move |_| {
            peak_cached.fetch_max(rustymetal::alloc::cached_bytes(), Ordering::Relaxed);
        }));
    }
    let prompt = "a".repeat(prompt_tokens);
    let (allocs0, reuses0) = rustymetal::alloc::prefill_scratch_stats();
    let decode = std::thread::spawn(move || complete(addr, "a", "hi", 600));
    let wait_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < wait_deadline && sched_a.slot_snapshots()[0].n_decoded < 1 {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(sched_a.slot_snapshots()[0].is_processing, "model a must be actively decoding");
    let prefill = std::thread::spawn(move || complete(addr, "b", &prompt, 1));
    let (code_a, body_a) = decode.join().unwrap();
    let (code_b, body_b) = prefill.join().unwrap();
    assert_eq!(code_a, 200, "{body_a}");
    assert_eq!(code_b, 200, "{body_b}");
    let (allocs1, reuses1) = rustymetal::alloc::prefill_scratch_stats();
    let (allocs, reuses) = (allocs1 - allocs0, reuses1 - reuses0);
    let contended_max = peak_cached.load(Ordering::Relaxed);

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
        reuses >= 20 && reuses > allocs && contended_max >= 512 << 10,
        "prefill scratch not retained during decode+prefill: allocs={allocs}, reuses={reuses}, max cached {contended_max} bytes (pool cap {cap})"
    );
    assert!(
        idle_after <= cap,
        "prefill scratch not released on idle: cached {idle_after} bytes (pool cap {cap}, contended max {contended_max})"
    );
}

fn preloaded_slots(alias: &str, seed: u64, slots: usize, chunk: usize, ctx: usize) -> PreloadedModel {
    let mut p = preloaded(alias, seed, chunk, ctx);
    p.cfg.serve.slots = slots;
    p
}

fn complete_opts(
    addr: SocketAddr, model: &str, prompt: &str, max_tokens: usize, cache_prompt: bool, logprobs: bool,
) -> (u16, String) {
    let lp = if logprobs { ",\"logprobs\":1" } else { "" };
    let body = format!(
        r#"{{"model":"{model}","prompt":"{prompt}","max_tokens":{max_tokens},"temperature":0,"cache_prompt":{cache_prompt}{lp}}}"#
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

fn make_job(req_id: u64, prompt_tokens: Vec<u32>, cancelled: Arc<AtomicBool>) -> GenerationJob {
    let (tx, _rx) = mpsc::channel();
    GenerationJob {
        cache: Default::default(),
        req_id,
        prompt_tokens,
        system_prefix_len: 0,
        history_calls: 0,
        explicit_prefix_len: None,
        cache_prompt: false,
        stream: false,
        protocol: ThoughtProtocol::XmlThink { prefilled_open: false },
        split_reasoning: false,
        max_new: 2,
        loop_guard: None,
        params: SamplerChainParams::default(),
        custom_dry_breakers: false,
        seed: 0,
        stop_strings: Vec::new(),
        grammar: None,
        tools: None,
        ext: SampleExt::default(),
        lora: AdapterSetKey::default(),
        media: Vec::new(),
        audio: Vec::new(),
        cancelled,
        tx,
    }
}

/// Under `prefill_time_budget_ms: Some(1)` and active sibling decode on `"a"`:
/// 1. A cancelled 2000-token prefill on `"b"` returns `0` tokens so `ewma_ms_per_tok` stays
///    unpoisoned (`None`) and the next prefill still cold-starts at `512` (not `2048`).
/// 2. Budget-chunked Exact prefills (including 2-slot `late_bind_radix_prefix` prefix reuse)
///    produce identical greedy tokens + logprobs (`choices`) to an uncontended `None`-budget run.
/// 3. Mid-prefill router shutdown releases the resident prefill scratch in the shutdown epilogue.
#[test]
fn router_time_budget_under_sibling_decode_preserves_exact_output_and_ignores_cancel() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = GPU_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let saved_cap = rustymetal::alloc::max_cached_bytes();
    let cap = 256 << 10;
    rustymetal::alloc::set_max_cached_bytes(cap);
    rustymetal::alloc::clear_cache();

    let eval_prompt: String = (0..1200).map(|i| (b'a' + (i % 7) as u8) as char).collect();
    let ext_prompt = format!("{eval_prompt}{}", "z".repeat(200));
    let choices_of = |payload: &str| rustymetal::json::parse(payload).unwrap().get("choices").unwrap().clone();

    // Baseline (`prefill_time_budget_ms: None`, single-chunk 2048 prefill).
    let (ref_h, ref_jh) = spawn(RouterConfig::default(), vec![preloaded("b", 0xB0B, 2048, 4096)], vec![]);
    let (c1, ref_eval_body) = complete_opts(ref_h.local_addr(), "b", &eval_prompt, 8, false, true);
    let (c2, ref_ext_body) = complete_opts(ref_h.local_addr(), "b", &ext_prompt, 8, false, true);
    assert_eq!((c1, c2), (200, 200));
    let (ref_eval, ref_ext) = (choices_of(&ref_eval_body), choices_of(&ref_ext_body));
    stop(ref_h, ref_jh);

    // Contended router (`prefill_time_budget_ms: Some(1)`, configured `prefill_chunk: 2048`).
    let rcfg = RouterConfig { prefill_time_budget_ms: Some(1), ..RouterConfig::default() };
    let pre = vec![preloaded("a", 0xA11CE, 2048, 4096), preloaded_slots("b", 0xB0B, 2, 2048, 4096)];
    let (h, jh) = spawn(rcfg, pre, vec![]);
    let addr = h.local_addr();
    let sched_a = h.router().get_handle("a").unwrap().loaded().unwrap().sched;
    let sched_b = h.router().get_handle("b").unwrap().loaded().unwrap().sched;

    let seen_b_past: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
    let b_steps = Arc::new(AtomicUsize::new(0));
    let arm_pause = Arc::new(AtomicBool::new(false));
    let paused_mid_prefill = Arc::new(AtomicBool::new(false));
    {
        let router_ref = Arc::clone(h.router());
        let sched_b_hook = Arc::clone(&sched_b);
        let seen_hook = Arc::clone(&seen_b_past);
        let steps_hook = Arc::clone(&b_steps);
        let arm_hook = Arc::clone(&arm_pause);
        let paused_hook = Arc::clone(&paused_mid_prefill);
        h.router().set_step_hook(Arc::new(move |alias| {
            if alias == "a" {
                std::thread::sleep(Duration::from_millis(2));
            } else if alias == "b" {
                steps_hook.fetch_add(1, Ordering::Relaxed);
                let mut hit_mid_prefill = false;
                for s in sched_b_hook.slot_snapshots() {
                    if s.is_processing && s.n_decoded == 0 {
                        seen_hook.lock().unwrap().push(s.n_past);
                        if s.n_past >= 512 {
                            hit_mid_prefill = true;
                        }
                    }
                }
                if arm_hook.load(Ordering::Acquire) && hit_mid_prefill {
                    paused_hook.store(true, Ordering::Release);
                    while !router_ref.is_shutdown() {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                }
            }
        }));
    }

    let decode_a = std::thread::spawn(move || complete_opts(addr, "a", "hi", 400, false, false));
    let wait_deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < wait_deadline && sched_a.slot_snapshots()[0].n_decoded < 1 {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(sched_a.slot_snapshots()[0].is_processing, "model a must be actively decoding");

    // 1. Enqueue an already-cancelled 2000-token job while `ewma_ms_per_tok` is still `None`.
    let start_steps = b_steps.load(Ordering::Relaxed);
    let cancel_req = sched_b.alloc_req_id();
    sched_b
        .try_enqueue(make_job(cancel_req, vec![1u32; 2000], Arc::new(AtomicBool::new(true))))
        .unwrap();
    while Instant::now() < wait_deadline
        && (b_steps.load(Ordering::Relaxed) < start_steps + 3
            || sched_b.slot_snapshots().iter().any(|s| s.is_processing))
    {
        std::thread::sleep(Duration::from_millis(2));
    }

    // 2. Two concurrent Exact completions sharing the 1200-token prefix (exercises cold-start 512,
    //    budgeted chunks, and 2-slot `late_bind_radix_prefix` reuse) while `a` is still decoding.
    seen_b_past.lock().unwrap().clear();
    let p_eval = eval_prompt.clone();
    let t_eval = std::thread::spawn(move || complete_opts(addr, "b", &p_eval, 8, true, true));
    let t_ext = std::thread::spawn(move || complete_opts(addr, "b", &ext_prompt, 8, true, true));
    let (ce1, body_eval) = t_eval.join().unwrap();
    let (ce2, body_ext) = t_ext.join().unwrap();
    assert_eq!((ce1, ce2), (200, 200), "{body_eval} / {body_ext}");
    assert_eq!(choices_of(&body_eval), ref_eval, "Exact choices drifted under prefill_time_budget_ms=1");
    assert_eq!(choices_of(&body_ext), ref_ext, "Exact prefix-reused choices drifted under prefill_time_budget_ms=1");
    let snapshots = seen_b_past.lock().unwrap().clone();
    assert!(
        snapshots.contains(&512),
        "expected cold-start 512 chunk (unpoisoned by cancelled prefill), saw n_past snapshots {snapshots:?}"
    );

    let (ca, body_a) = decode_a.join().unwrap();
    assert_eq!(ca, 200, "{body_a}");

    // 3. Mid-prefill shutdown must release the resident prefill scratch in the shutdown epilogue.
    arm_pause.store(true, Ordering::Release);
    let mid_req = sched_b.alloc_req_id();
    sched_b
        .try_enqueue(make_job(mid_req, vec![2u32; 3000], Arc::new(AtomicBool::new(false))))
        .unwrap();
    while Instant::now() < wait_deadline && !paused_mid_prefill.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(paused_mid_prefill.load(Ordering::Acquire), "model b did not pause mid-prefill");
    assert!(
        rustymetal::alloc::cached_bytes() > cap,
        "expected resident prefill scratch above {cap} before mid-prefill shutdown"
    );
    stop(h, jh);
    let after_shutdown = rustymetal::alloc::cached_bytes();
    rustymetal::alloc::set_max_cached_bytes(saved_cap);
    assert!(
        after_shutdown <= cap,
        "mid-prefill router shutdown leaked scratch: cached {after_shutdown} bytes > cap {cap}"
    );
}
