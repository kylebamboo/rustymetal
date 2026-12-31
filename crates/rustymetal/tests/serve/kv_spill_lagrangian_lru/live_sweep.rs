use crate::paged_kv::{build_model, build_tokenizer};
use crate::tmp_path::TmpPath;
use rustymetal::json::{self, Json};
use rustymetal::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant};
use rustymetal::serve::spill_arena::KvSpillConfig;
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig,
    serve_router_preloaded,
};
use rustymetal::{AttnImpl, Device, Dtype, ExecMode};
use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MODEL: &str = "spill-sweep";
const WAIT: Duration = Duration::from_secs(20);

struct SpillServer {
    handle: RouterShutdownHandle,
    thread: Option<JoinHandle<()>>,
}

impl SpillServer {
    fn start(dir: &Path, slots: usize, deterministic: bool) -> Self {
        let cfg = ServeConfig {
            slots,
            ctx_size: 1024,
            prefill_chunk: 32,
            coop_prefill_chunk: Some(32),
            paged_kv: true,
            kv_config: KvCacheConfig {
                quant: Some(KvQuant::SealedTq4),
                store_dtype: Some(Dtype::BF16),
                dyadic_sparse: Some(DyadicSparseConfig::new(2)),
                ..KvCacheConfig::default()
            },
            ..ServeConfig::default()
        };
        let mut entry = ModelEntryConfig::from_serve(MODEL, None, cfg);
        entry.exec_mode = ExecMode::Fast;
        entry.device = Device::Gpu;
        entry.serve.persist.kv_spill = KvSpillConfig {
            spill_dir: Some(dir.to_path_buf()),
            gpu_pages: Some(2),
            deterministic,
            // Hold the storage format fixed when checking bit-exact generated text across schedules.
            transcode_v2b: false,
            ..KvSpillConfig::default()
        };
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = thread::spawn(move || {
            let mut model = build_model(Device::Gpu);
            model.exec_mode = ExecMode::Fast;
            model.attn_impl = AttnImpl::Exact;
            let pre = PreloadedModel {
                cfg: entry,
                model,
                draft: None,
                tok: build_tokenizer(),
            };
            let router = RouterConfig {
                metrics: true,
                ..RouterConfig::default()
            };
            serve_router_preloaded(listener, router, vec![pre], vec![], Some(tx))
                .unwrap()
                .1
                .unwrap();
        });
        Self {
            handle: rx.recv_timeout(WAIT).unwrap(),
            thread: Some(thread),
        }
    }

    fn addr(&self) -> SocketAddr {
        self.handle.local_addr()
    }
}

impl Drop for SpillServer {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(thread) = self.thread.take() {
            let result = thread.join();
            if !std::thread::panicking() {
                result.unwrap();
            }
        }
    }
}

fn start_post(addr: SocketAddr, path: &str, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(WAIT)).unwrap();
    write!(
        stream,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    stream
}

fn post(addr: SocketAddr, path: &str, body: &str) -> (u16, String, Json) {
    let mut response = String::new();
    start_post(addr, path, body)
        .read_to_string(&mut response)
        .unwrap();
    let (headers, payload) = response.split_once("\r\n\r\n").unwrap();
    let code = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let json = json::parse(payload).unwrap_or_else(|e| panic!("{path}: {e}: {response}"));
    (code, headers.to_owned(), json)
}

fn completion_payload(prompt: &str, stream: bool, max_tokens: usize) -> String {
    format!(
        r#"{{"model":"{MODEL}","prompt":"{prompt}","max_tokens":{max_tokens},"temperature":0,"cache_prompt":true,"stream":{stream}}}"#
    )
}

fn complete(addr: SocketAddr, prompt: &str, max_tokens: usize) -> (String, u64) {
    let (code, _, json) = post(
        addr,
        "/v1/completions",
        &completion_payload(prompt, false, max_tokens),
    );
    assert_eq!(code, 200, "{json:?}");
    let text = json.get("choices").unwrap().as_array().unwrap()[0]
        .get("text")
        .unwrap()
        .as_str()
        .unwrap()
        .to_owned();
    let cached = json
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

fn erase(addr: SocketAddr, slot: usize) -> u64 {
    let (code, _, json) = post(
        addr,
        &format!("/slots/{slot}?action=erase&model={MODEL}"),
        "",
    );
    assert_eq!(code, 200, "{json:?}");
    assert_eq!(json.get("id_slot").unwrap().as_u64(), Some(slot as u64));
    json.get("n_erased").unwrap().as_u64().unwrap()
}

fn slab_ids(dir: &Path) -> BTreeSet<(u64, u64)> {
    fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let metadata = entry.unwrap().metadata().unwrap();
            (metadata.dev(), metadata.ino())
        })
        .collect()
}

fn open_file_ids() -> BTreeSet<(u64, u64)> {
    // Include unlinked files: their inode must disappear from the process's descriptor table too.
    let out = Command::new("/usr/sbin/lsof")
        .args(["-nP", "-F", "fDi", "-p", &std::process::id().to_string()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "lsof: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut descriptors = BTreeSet::new();
    let mut device = None;
    let mut numbered_fd = false;
    for line in String::from_utf8(out.stdout).unwrap().lines() {
        if let Some(fd) = line.strip_prefix('f') {
            numbered_fd = fd.parse::<u32>().is_ok();
            device = None;
        } else if let Some(hex) = line.strip_prefix("D0x") {
            device = u64::from_str_radix(hex, 16).ok();
        } else if numbered_fd
            && let Some(dev) = device
            && let Some(inode) = line.strip_prefix('i').and_then(|n| n.parse().ok())
        {
            descriptors.insert((dev, inode));
        }
    }
    descriptors
}

fn prime_shared_prefix(addr: SocketAddr, prefix: &str) {
    let seed = format!("{prefix}{}", "w".repeat(172));
    let (code, _, seeded) = post(
        addr,
        "/v1/completions",
        &format!(
            r#"{{"model":"{MODEL}","prompt":"{seed}","max_tokens":1,"temperature":0,"cache_prompt":true,"cache_prefix_tokens":{}}}"#,
            prefix.len()
        ),
    );
    assert_eq!(code, 200, "{seeded:?}");

    // The idle slot owns a longer prompt. Reusing its shared prefix with a different suffix
    // truncates that sequence before the HTTP erase forces later requests through radix forks.
    // 336 tokens is a sealed-page boundary (16 sink rows + 5 × 64 rows). An interior
    // prefix of an already sealed page would force the native path to round down.
    let boundary = 336;
    let truncate = format!("{}{}", &seed[..boundary], "z".repeat(88));
    assert_eq!(complete(addr, &truncate, 1).1, boundary as u64);
    assert!(erase(addr, 0) > boundary as u64);
    assert_eq!(erase(addr, 1), 0, "truncating request used the other slot");
}

#[test]
fn live_cow_siblings_survive_abort_storm_at_two_gpu_pages() {
    let dir = TmpPath::dir("spill-cow-storm", "slabs");
    let server = SpillServer::start(&dir, 2, true);
    let addr = server.addr();
    let model = server.handle.router().get_handle(MODEL).unwrap();
    let sched = model.loaded().unwrap().sched;
    let prefix = "p".repeat(273);
    prime_shared_prefix(addr, &prefix);
    let mut inodes = slab_ids(&dir);
    assert!(!inodes.is_empty(), "the shared radix prefix never spilled");
    assert!(
        !inodes.is_disjoint(&open_file_ids()),
        "lsof did not identify open spill slabs"
    );

    let mut survivor_outputs = Vec::new();
    for (victim_byte, survivor_byte) in [('v', 's'), ('x', 't'), ('y', 'u')] {
        let victim = format!("{prefix}{}", victim_byte.to_string().repeat(416));
        // The prefill scheduler picks the shortest remaining prompt. Give the sibling
        // less work even after the victim has run its first chunk, so both forks write.
        let survivor_prompt = format!("{prefix}{}", survivor_byte.to_string().repeat(290));
        let prefix_len = prefix.len();
        let baseline = model.metrics_snapshot().2;
        let (paused_tx, paused) = mpsc::channel();
        let (resume, resume_rx) = mpsc::channel();
        let phase = Mutex::new((0, resume_rx));
        let hook_sched = Arc::clone(&sched);
        server.handle.router().set_step_hook(Arc::new(move |_| {
            let mut phase = phase.lock().unwrap();
            if phase.0 == 2 {
                return;
            }
            let active: Vec<_> = hook_sched
                .slot_snapshots()
                .into_iter()
                .filter(|slot| {
                    slot.is_processing && slot.n_past > prefix_len && slot.n_decoded == 0
                })
                .collect();
            if active.len() == phase.0 + 1 {
                phase.0 += 1;
                if paused_tx.send(active).is_ok() {
                    let _ = phase.1.recv_timeout(WAIT);
                }
            }
        }));
        let victim_socket = start_post(
            addr,
            "/v1/completions",
            &completion_payload(&victim, true, 256),
        );
        let first = paused.recv_timeout(WAIT).unwrap();
        let victim_id = first[0].id;
        assert!(first[0].n_past < victim.len(), "{first:?}");
        let survivor = survivor_prompt.clone();
        let live = thread::spawn(move || complete(addr, &survivor, 8));
        let deadline = Instant::now() + WAIT;
        while model.metrics_snapshot().2.queue_depth != 1 {
            assert!(Instant::now() < deadline, "sibling request never queued");
            thread::sleep(Duration::from_millis(1));
        }
        resume.send(()).unwrap();
        let both = paused.recv_timeout(WAIT).unwrap();
        assert!(
            both.iter()
                .any(|s| s.id == victim_id && s.n_past < victim.len()),
            "{both:?}"
        );
        assert!(
            both.iter()
                .any(|s| s.id != victim_id && s.n_past < survivor_prompt.len()),
            "{both:?}"
        );

        inodes.extend(slab_ids(&dir));
        victim_socket.shutdown(Shutdown::Both).unwrap();
        drop(victim_socket);
        resume.send(()).unwrap();
        let (text, cached) = live.join().unwrap();
        assert_eq!(
            cached, prefix_len as u64,
            "sibling did not reuse the shared fork"
        );
        assert!(!text.is_empty(), "surviving completion returned no text");
        survivor_outputs.push((survivor_prompt, text));

        // The survivor's HTTP response can finish before the scheduler records completion,
        // and the disconnected victim can still be prefilling. Wait for both slots to drain.
        let deadline = Instant::now() + WAIT;
        let expected_completed = baseline.requests_completed + 1;
        let metrics = loop {
            let slots = sched.slot_snapshots();
            let metrics = model.metrics_snapshot().2;
            if slots.iter().all(|slot| !slot.is_processing)
                && metrics.requests_completed >= expected_completed
            {
                assert_eq!(slots[victim_id].n_decoded, 0, "{slots:?}");
                break metrics;
            }
            assert!(
                Instant::now() < deadline,
                "slots did not drain with {expected_completed} completed requests: {slots:?}, {metrics:?}"
            );
            thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(metrics.requests_completed, expected_completed, "{metrics:?}");
        assert_eq!(metrics.model_failures, 0, "{metrics:?}");
        assert!(
            metrics.kv_spill_page_outs > baseline.kv_spill_page_outs,
            "{metrics:?}"
        );
        inodes.extend(slab_ids(&dir));
        erase(addr, victim_id);
        assert!(erase(addr, 1 - victim_id) > prefix_len as u64);
        assert!(sched.slot_snapshots().iter().all(|slot| slot.n_past == 0));
    }
    drop(server);
    assert!(
        slab_ids(&dir).is_empty(),
        "spill files remained after shutdown"
    );
    assert!(
        inodes.is_disjoint(&open_file_ids()),
        "spill file descriptors remained after shutdown"
    );

    let reference_dir = TmpPath::dir("spill-cow-control", "slabs");
    let reference = SpillServer::start(&reference_dir, 2, true);
    let addr = reference.addr();
    prime_shared_prefix(addr, &prefix);
    for (prompt, text) in survivor_outputs {
        let (serial, cached) = complete(addr, &prompt, 8);
        assert_eq!(cached, prefix.len() as u64);
        assert_eq!(serial, text, "sibling output differed from serial replay");
        erase(addr, 0);
        erase(addr, 1);
    }
}

#[test]
fn live_responses_escalation_is_per_turn_under_nondeterministic_spill() {
    let dir = TmpPath::dir("spill-responses-chain", "slabs");
    let server = SpillServer::start(&dir, 1, false);
    let addr = server.addr();
    let model = server.handle.router().get_handle(MODEL).unwrap();
    let mut previous = None;
    let mut exact_count = 0;
    let mut input_tokens = 0;
    for (turn, flag) in [
        "true",
        "false",
        r#""true""#,
        "false",
        "true",
        "[]",
        "false",
        "{}",
        "true",
    ]
    .into_iter()
    .enumerate()
    {
        let link = previous.as_ref().map_or_else(String::new, |id| {
            format!(r#","previous_response_id":"{id}""#)
        });
        let input = if previous.is_none() {
            "alpha beta gamma ".repeat(18)
        } else {
            format!("turn {turn}")
        };
        let (code, headers, response) = post(
            addr,
            "/v1/responses",
            &format!(
                r#"{{"model":"{MODEL}","input":"{input}","max_output_tokens":2,"temperature":0,"stream":false,"kv_spill_escalate_exact":{flag}{link}}}"#
            ),
        );
        let metrics = model.metrics_snapshot().2;
        if turn == 0 {
            assert_eq!(code, 400, "{response:?}");
            let error = response.get("error").unwrap();
            assert_eq!(error.get("type").and_then(Json::as_str), Some("invalid_request_error"));
            assert_eq!(
                error.get("message").and_then(Json::as_str),
                Some("kv_spill_escalate_exact requires previous_response_id")
            );
            assert_eq!(metrics.kv_spill_escalated_exact, 0);
            continue;
        }
        if !matches!(flag, "true" | "false") {
            assert_eq!(code, 400, "{response:?}");
            assert!(
                response
                    .get("error")
                    .unwrap()
                    .get("message")
                    .unwrap()
                    .as_str()
                    .unwrap()
                    .contains("kv_spill_escalate_exact\" must be a boolean"),
                "{response:?}"
            );
            assert_eq!(metrics.kv_spill_escalated_exact, exact_count);
            continue;
        }

        assert_eq!(code, 200, "{response:?}");
        let should_escalate = previous.is_some() && flag == "true";
        assert_eq!(
            headers
                .to_ascii_lowercase()
                .contains("x-rustymetal-kv-spill: escalated_exact;"),
            should_escalate,
            "turn {turn}: {headers}"
        );
        exact_count += u64::from(should_escalate);
        assert_eq!(metrics.kv_spill_escalated_exact, exact_count, "turn {turn}");
        if let Some(prev) = previous.as_deref() {
            assert_eq!(
                response.get("previous_response_id").unwrap().as_str(),
                Some(prev)
            );
        }
        let current = response
            .get("usage")
            .unwrap()
            .get("input_tokens")
            .unwrap()
            .as_u64()
            .unwrap();
        assert!(
            current > input_tokens,
            "turn {turn} lost linked input history: {response:?}"
        );
        input_tokens = current;
        let id = response.get("id").unwrap().as_str().unwrap();
        assert_ne!(Some(id), previous.as_deref());
        previous = Some(id.to_owned());
    }
    assert_eq!(exact_count, 2);
    assert!(
        model.metrics_snapshot().2.kv_spill_page_outs > 0,
        "chain never exercised live KV spill"
    );
    drop(server);
    assert!(slab_ids(&dir).is_empty());
}
