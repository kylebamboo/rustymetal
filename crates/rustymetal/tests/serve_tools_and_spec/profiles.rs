#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Phase 1 Serve Profiles Slice 1 (`serve-profiles-and-tile-slack`) acceptance tests:
//! - All 6 `ServeProfile` variants + pinned error string + `models.json` `"profile"`
//! - `CoopChunkPolicy::chunk_for_tick` Pillar 3 tile-slack arithmetic & preserved `Auto`/`Interactive`/`Batch`
//! - `ServeProfilePolicy::derive` & `code_radix_max_bytes` bounds
//! - Synthetic multi-slot `serve` + router `GET /props` (`"profile"`) & `GET /metrics`
//!   (`rustymetal:piggyback_*`, `rustymetal:decode_stalls_gt*`, `rustymetal:model_*`).

#[allow(unused_imports)]
pub(crate) use crate::agentic;

use rustymetal::json;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::serve::profile::{
    CODE_GRAMMAR_DFA_LRU_CAP, CODE_RADIX_CAP, RADIX_MAX_BYTES, RADIX_MIN_BYTES, code_radix_max_bytes,
};
use rustymetal::serve::{
    CoopChunkPolicy, ModelEntryConfig, PreloadedModel, RouterConfig, ServeConfig, ServeProfile,
    ServeProfilePolicy, ShutdownHandle, check_models_config_cli_flags, parse_router_config_json,
    serve_router_preloaded, serve_with_listener,
};
use rustymetal::{Device, Error};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;

fn http_req(addr: SocketAddr, method: &str, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let text = String::from_utf8(raw).unwrap();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
    let code: u16 = head.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, body_part.to_string())
}

fn prom_metric_u64(body: &str, series: &str) -> u64 {
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix(series)
            && let Some(val) = rest.strip_prefix(' ')
        {
            return val.trim().parse::<u64>().unwrap_or_else(|e| panic!("parse {series} ({line}): {e}"));
        }
    }
    panic!("missing Prometheus series {series:?} in:\n{body}");
}

fn spawn_server(
    cfg: ServeConfig,
) -> (ShutdownHandle, std::thread::JoinHandle<()>) {
    let model = agentic::build_tiny_model(Device::Cpu);
    let tok = agentic::build_agentic_tokenizer();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let jh = std::thread::spawn(move || {
        let (_, res) = serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap();
        res.unwrap();
    });
    (rx.recv().unwrap(), jh)
}

#[test]
fn parse_profile_all_variants_and_pinned_error() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases = [
        ("auto", ServeProfile::Auto),
        ("interactive", ServeProfile::Interactive),
        ("code", ServeProfile::Code),
        ("desktop", ServeProfile::Desktop),
        ("team", ServeProfile::Team),
        ("batch", ServeProfile::Batch),
    ];
    for (name, want) in cases {
        let parsed = ServeProfile::parse(name).unwrap();
        assert_eq!(parsed, want);
        assert_eq!(parsed.as_str(), name);
    }

    for bad in ["turbo", "", "Desktop", "coding"] {
        let err = ServeProfile::parse(bad).unwrap_err();
        let want = format!(
            "unknown --profile {bad:?} (expected auto, interactive, code, desktop, team, or batch)"
        );
        assert!(
            matches!(err, Error::InvalidArgument(ref m) if m == &want),
            "bad={bad:?}: expected InvalidArgument({want:?}), got {err:?}"
        );
    }

    // `models.json` parsing: inherited default + per-model overrides across all 6 variants.
    let cfg = parse_router_config_json(
        r#"{
            "defaults": { "profile": "code" },
            "models": [
                { "alias": "m_code", "path": "/tmp/a.gguf" },
                { "alias": "m_desk", "path": "/tmp/b.gguf", "profile": "desktop" },
                { "alias": "m_team", "path": "/tmp/c.gguf", "profile": "team" },
                { "alias": "m_inter", "path": "/tmp/d.gguf", "profile": "interactive" },
                { "alias": "m_batch", "path": "/tmp/e.gguf", "profile": "batch" },
                { "alias": "m_auto", "path": "/tmp/f.gguf", "profile": "auto" }
            ]
        }"#,
    )
    .unwrap();
    let got: Vec<ServeProfile> = cfg.models.iter().map(|m| m.serve.profile).collect();
    assert_eq!(
        got,
        vec![
            ServeProfile::Code,
            ServeProfile::Desktop,
            ServeProfile::Team,
            ServeProfile::Interactive,
            ServeProfile::Batch,
            ServeProfile::Auto,
        ]
    );

    // Invalid `models.json` `"profile"` fails with the exact pinned string.
    let err = parse_router_config_json(
        r#"{ "models": [ { "alias": "x", "path": "/tmp/x.gguf", "profile": "turbo" } ] }"#,
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            Error::InvalidArgument(ref m)
                if m == "unknown --profile \"turbo\" (expected auto, interactive, code, desktop, team, or batch)"
        ),
        "{err:?}"
    );

    // `--models-config` CLI conflict check maps `--profile` to `"profile"`.
    let err = check_models_config_cli_flags(["--profile"]).unwrap_err().to_string();
    assert!(
        err.contains("--profile (set \"profile\" in the file, per model or under \"defaults\")"),
        "{err}"
    );

    // Real CLI `rustymetal serve --profile turbo` exits with code 2 and the exact pinned string.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["serve", "--profile", "turbo"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2), "stderr={}", String::from_utf8_lossy(&out.stderr));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("unknown --profile \"turbo\" (expected auto, interactive, code, desktop, team, or batch)"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn coop_chunk_policy_tile_slack_and_preserved_profiles() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base = CoopChunkPolicy {
        profile: ServeProfile::Auto,
        explicit_override: None,
        prefill_chunk: 2048,
        arch_floor: 1024,
        mem_ceiling: 2048,
    };

    // 1. Preserved Auto / Interactive / Batch contracts (unchanged).
    assert_eq!(base.chunk_for_tick(true, 0, 2, 4, false, true, 4, true, None), 1024);
    assert_eq!(base.chunk_for_tick(true, 1, 2, 4, false, false, 4, true, None), 2048);
    assert_eq!(base.chunk_for_tick(true, 0, 4, 4, false, true, 4, true, None), 2048);
    assert_eq!(base.chunk_for_tick(true, 0, 2, 4, true, false, 4, false, None), 2048);
    assert_eq!(base.chunk_for_tick(false, 0, 1, 4, false, false, 0, false, None), 2048);

    let inter = CoopChunkPolicy { profile: ServeProfile::Interactive, ..base };
    assert_eq!(inter.chunk_for_tick(true, 5, 4, 4, true, true, 4, true, None), 1024);

    let batch = CoopChunkPolicy { profile: ServeProfile::Batch, mem_ceiling: 1024, ..base };
    assert_eq!(batch.chunk_for_tick(true, 0, 1, 4, false, false, 1, true, None), 1024);

    // 2. Pillar 3 tile-slack on Desktop (c = 1 whenever ANY stream: true slot decodes, even on non-zero slots
    //    or alongside non-streaming background jobs / pending queue!).
    let desk = CoopChunkPolicy { profile: ServeProfile::Desktop, ..base };
    assert_eq!(desk.chunk_for_tick(true, 0, 2, 4, false, false, 1, true, None), 63);
    assert_eq!(desk.chunk_for_tick(true, 5, 4, 4, true, true, 4, true, None), 60);
    assert_eq!(desk.chunk_for_tick(true, 0, 4, 4, true, true, 48, true, None), 16);
    // M_decode >= 64 -> floor 16.
    assert_eq!(desk.chunk_for_tick(true, 0, 4, 4, true, true, 64, true, None), 16);
    assert_eq!(desk.chunk_for_tick(true, 0, 4, 4, true, true, 96, true, None), 16);
    // Background-only decode on Desktop (no stream: true decoding) -> relaxes to c = 2.
    assert_eq!(desk.chunk_for_tick(true, 0, 2, 4, true, false, 4, false, None), 124);
    // No active decode -> full ceil.
    assert_eq!(desk.chunk_for_tick(false, 0, 1, 4, false, false, 0, false, None), 2048);

    // 3. Code & Team (c = 2).
    for prof in [ServeProfile::Code, ServeProfile::Team] {
        let p = CoopChunkPolicy { profile: prof, ..base };
        assert_eq!(p.chunk_for_tick(true, 0, 2, 4, false, false, 1, true, None), 127);
        assert_eq!(p.chunk_for_tick(true, 3, 4, 4, true, true, 8, true, None), 120);
        assert_eq!(p.chunk_for_tick(true, 0, 4, 4, false, false, 112, true, None), 16);
        assert_eq!(p.chunk_for_tick(true, 0, 4, 4, false, false, 160, true, None), 16);
        assert_eq!(p.chunk_for_tick(false, 0, 1, 4, false, false, 0, false, None), 2048);
    }

    // 4. `--prefill-chunk 8` edge case (ceil < 16 must clamp AFTER .max(16), never returning 16).
    for prof in [ServeProfile::Desktop, ServeProfile::Code, ServeProfile::Team] {
        let tiny = CoopChunkPolicy { profile: prof, prefill_chunk: 8, ..base };
        assert_eq!(tiny.chunk_for_tick(true, 0, 2, 4, false, false, 4, true, None), 8);
        assert_eq!(tiny.chunk_for_tick(true, 0, 2, 4, false, false, 80, true, None), 8);
    }

    // 5. `slot_chunk` sliding-window / chunked cache clamp applied last.
    assert_eq!(desk.chunk_for_tick(true, 0, 2, 4, false, false, 4, true, Some(12)), 12);
    assert_eq!(desk.chunk_for_tick(true, 0, 2, 4, false, false, 80, true, Some(12)), 12);
    let code = CoopChunkPolicy { profile: ServeProfile::Code, ..base };
    assert_eq!(code.chunk_for_tick(true, 0, 2, 4, false, false, 4, true, Some(32)), 32);

    // 6. Explicit `--coop-prefill-chunk` override wins over tile-slack across all profiles.
    for prof in [
        ServeProfile::Auto,
        ServeProfile::Interactive,
        ServeProfile::Code,
        ServeProfile::Desktop,
        ServeProfile::Team,
        ServeProfile::Batch,
    ] {
        let pinned = CoopChunkPolicy { profile: prof, explicit_override: Some(384), ..base };
        assert!(!pinned.uses_tile_slack(true));
        assert_eq!(pinned.chunk_for_tick(true, 4, 4, 4, true, true, 4, true, None), 384);
        assert_eq!(pinned.chunk_for_tick(false, 4, 4, 4, true, true, 0, false, None), 2048);
        assert_eq!(pinned.chunk_for_tick(true, 4, 4, 4, true, true, 4, true, Some(128)), 128);
    }

    // 7. ServeProfilePolicy derivation & bounded Code Radix/DFA caps.
    const GIB: u64 = 1 << 30;
    const MIB: usize = 1 << 20;
    assert_eq!(code_radix_max_bytes(64 * GIB, 4 * (1 << 30)), RADIX_MAX_BYTES);
    assert_eq!(code_radix_max_bytes(16 * GIB, 2 * (1 << 30)), 4 * (1 << 30));
    // Headroom < 8 GiB -> clamped <= default.
    assert_eq!(code_radix_max_bytes(6 * GIB, 1 << 30), 1 << 30);
    // Tiny headroom -> 128 MiB floor.
    assert_eq!(code_radix_max_bytes(256 * (1 << 20), 512 * MIB), RADIX_MIN_BYTES);
    assert_eq!(code_radix_max_bytes(0, 512 * MIB), RADIX_MIN_BYTES);

    let p_desk = ServeProfilePolicy::derive(ServeProfile::Desktop, (128, 4), true, true, 32 * GIB, 2 << 30);
    assert_eq!(p_desk.tile_slack_cap_c, Some(1));
    assert!(p_desk.foreground_stream_priority);
    assert!(!p_desk.allow_host_cpu_draft);
    assert_eq!(p_desk.radix_cap, None);
    assert_eq!(p_desk.grammar_dfa_lru_cap, None);

    let p_code = ServeProfilePolicy::derive(ServeProfile::Code, (1, 1), false, false, 16 * GIB, 2 << 30);
    assert_eq!(p_code.tile_slack_cap_c, Some(2));
    assert!(!p_code.foreground_stream_priority);
    assert!(p_code.allow_host_cpu_draft);
    assert_eq!(p_code.radix_cap, Some(CODE_RADIX_CAP));
    assert_eq!(p_code.radix_max_bytes, Some(4 << 30));
    assert_eq!(p_code.grammar_dfa_lru_cap, Some(CODE_GRAMMAR_DFA_LRU_CAP));
    assert!(p_code.prewarm_json_object_grammar);

    let p_team = ServeProfilePolicy::derive(ServeProfile::Team, (64, 4), true, false, 32 * GIB, 2 << 30);
    assert_eq!(p_team.tile_slack_cap_c, Some(2));
    assert!(!p_team.foreground_stream_priority);
    assert!(p_team.allow_host_cpu_draft);

    for legacy in [ServeProfile::Auto, ServeProfile::Interactive, ServeProfile::Batch] {
        let pol = ServeProfilePolicy::derive(legacy, (1, 1), false, false, 32 * GIB, 2 << 30);
        assert_eq!(pol.tile_slack_cap_c, None);
        assert!(!pol.foreground_stream_priority);
        assert!(pol.allow_host_cpu_draft);
        assert_eq!(pol.radix_cap, None);
    }
}

#[test]
fn synthetic_multislot_serve_props_metrics_piggyback_and_router_series() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Part A: Single-model Desktop server with 4 slots & metrics enabled.
    let cfg = ServeConfig {
        port: 0,
        slots: 4,
        ctx_size: 512,
        prefill_chunk: 256,
        profile: ServeProfile::Desktop,
        default_max_tokens: 64,
        alias: "desk-model".into(),
        reasoning_split: false,
        metrics: true,
        kv_config: KvCacheConfig::default(),
        ..ServeConfig::default()
    };
    let (handle, jh) = spawn_server(cfg);
    let addr = handle.local_addr();

    // 1. GET /props exposes `"profile":"desktop"`.
    let (cp, bp) = http_req(addr, "GET", "/props", "");
    assert_eq!(cp, 200, "{bp}");
    let jp = json::parse(&bp).unwrap();
    assert_eq!(jp.get("profile").and_then(json::Json::as_str), Some("desktop"), "{bp}");

    // 2. Start a streaming foreground request so a `stream: true` slot enters active decode,
    //    then fire concurrent 180-byte prompts (> 63 tile-slack cap) to trigger piggyback + tile cap.
    let (first_tok_tx, first_tok_rx) = mpsc::channel::<()>();
    let stream_thread = std::thread::spawn(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        let payload = r#"{"prompt":"hi","max_tokens":140,"temperature":0,"stream":true,"cache_prompt":false}"#;
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut reader = BufReader::new(s);
        let mut line = String::new();
        let mut notified = false;
        while reader.read_line(&mut line).unwrap() > 0 {
            if !notified && line.starts_with("data: {") {
                notified = true;
                let _ = first_tok_tx.send(());
            }
            line.clear();
        }
        assert!(notified, "foreground SSE stream must emit tokens");
    });

    first_tok_rx.recv().unwrap();

    // Launch 2 background non-streaming requests with 180-byte prompts while foreground decodes.
    let long_prompt = "x".repeat(180);
    let bg_threads: Vec<_> = (0..2)
        .map(|i| {
            let prompt = format!("{i}{long_prompt}");
            std::thread::spawn(move || {
                let body = format!(
                    r#"{{"prompt":"{prompt}","max_tokens":2,"temperature":0,"stream":false,"cache_prompt":false}}"#
                );
                let (code, resp) = http_req(addr, "POST", "/v1/completions", &body);
                assert_eq!(code, 200, "{resp}");
            })
        })
        .collect();

    for t in bg_threads {
        t.join().unwrap();
    }
    stream_thread.join().unwrap();

    // 3. Verify GET /metrics exposes all 5 rustymetal:* series and observed piggyback + tile-cap.
    let (cm, bm) = http_req(addr, "GET", "/metrics", "");
    assert_eq!(cm, 200, "{bm}");
    let pb_steps = prom_metric_u64(&bm, "rustymetal:piggyback_steps_total");
    let pb_toks = prom_metric_u64(&bm, "rustymetal:piggyback_prefill_tokens_total");
    let pb_capped = prom_metric_u64(&bm, "rustymetal:piggyback_tile_capped_total");
    let _gt30 = prom_metric_u64(&bm, "rustymetal:decode_stalls_gt30ms_total");
    let _gt50 = prom_metric_u64(&bm, "rustymetal:decode_stalls_gt50ms_total");
    assert!(pb_steps >= 1, "expected >= 1 piggyback step, got {pb_steps}\n{bm}");
    assert!(pb_toks >= 1, "expected >= 1 piggyback prefill token, got {pb_toks}\n{bm}");
    assert!(pb_capped >= 1, "expected >= 1 tile-capped piggyback step on Desktop, got {pb_capped}\n{bm}");

    handle.shutdown();
    jh.join().unwrap();

    // Part B: Multi-model router exposes `"profile"` on `/props?model=...` and all 5 `rustymetal:model_*` series.
    let mut cfg_code = ServeConfig {
        port: 0,
        slots: 2,
        ctx_size: 256,
        prefill_chunk: 128,
        profile: ServeProfile::Code,
        alias: "coder".into(),
        reasoning_split: false,
        metrics: true,
        kv_config: KvCacheConfig::default(),
        ..ServeConfig::default()
    };
    cfg_code.default_max_tokens = 8;
    let mut cfg_desk = cfg_code.clone();
    cfg_desk.profile = ServeProfile::Desktop;
    cfg_desk.alias = "desk".into();

    let pre_code = PreloadedModel {
        cfg: ModelEntryConfig::from_serve("coder", None, cfg_code),
        model: agentic::build_tiny_model(Device::Cpu),
        draft: None,
        tok: agentic::build_agentic_tokenizer(),
    };
    let pre_desk = PreloadedModel {
        cfg: ModelEntryConfig::from_serve("desk", None, cfg_desk),
        model: agentic::build_tiny_model(Device::Cpu),
        draft: None,
        tok: agentic::build_agentic_tokenizer(),
    };
    let rcfg = RouterConfig {
        port: 0,
        metrics: true,
        default_model: Some("coder".into()),
        ..RouterConfig::default()
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (rtx, rrx) = mpsc::channel();
    let rjh = std::thread::spawn(move || {
        let (_, res) = serve_router_preloaded(listener, rcfg, vec![pre_code, pre_desk], vec![], Some(rtx)).unwrap();
        res.unwrap();
    });
    let rhandle = rrx.recv().unwrap();
    let raddr = rhandle.local_addr();

    for (alias, want_profile) in [("coder", "code"), ("desk", "desktop")] {
        let (code, body) = http_req(raddr, "GET", &format!("/props?model={alias}"), "");
        assert_eq!(code, 200, "{body}");
        let j = json::parse(&body).unwrap();
        assert_eq!(j.get("profile").and_then(json::Json::as_str), Some(want_profile), "{body}");
    }

    let (crm, brm) = http_req(raddr, "GET", "/metrics", "");
    assert_eq!(crm, 200, "{brm}");
    for alias in ["coder", "desk"] {
        for metric in [
            "rustymetal:model_piggyback_steps_total",
            "rustymetal:model_piggyback_prefill_tokens_total",
            "rustymetal:model_piggyback_tile_capped_total",
            "rustymetal:model_decode_stalls_gt30ms_total",
            "rustymetal:model_decode_stalls_gt50ms_total",
        ] {
            let series = format!("{metric}{{model=\"{alias}\"}}");
            let _ = prom_metric_u64(&brm, &series);
        }
    }

    rhandle.shutdown();
    rjh.join().unwrap();
}

#[test]
fn router_dispatch_scopes_t1_thresholds_per_model_and_restores_on_unwind() {
    use rustymetal::{ExecMode, T1Thresholds, T1ThresholdsGuard, active_t1_thresholds};
    use std::sync::Arc;

    let custom = T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT };
    let outer = T1Thresholds { t1_gemm_min_m: 16, ..T1Thresholds::DEFAULT };
    let preloaded = [
        ("exact", Device::Gpu, ExecMode::Exact, false),
        ("untuned", Device::Gpu, ExecMode::Fast, true),
        ("tuned", Device::Gpu, ExecMode::Fast, false),
    ].into_iter().map(|(alias, device, exec, no_tune_profile)| {
        let serve = ServeConfig {
            t1_thresholds: custom, no_tune_profile, slots: 1, ctx_size: 256, prefill_chunk: 64,
            ..ServeConfig::default()
        };
        let mut model = agentic::build_tiny_model(device);
        model.exec_mode = exec;
        PreloadedModel {
            cfg: ModelEntryConfig::from_serve(alias, None, serve),
            model, draft: None, tok: agentic::build_agentic_tokenizer(),
        }
    }).collect();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let server = std::thread::spawn(move || {
        let _outer = T1ThresholdsGuard::new(outer).unwrap();
        let (_, res) = serve_router_preloaded(listener, RouterConfig::default(), preloaded, vec![], Some(tx)).unwrap();
        res.unwrap();
        active_t1_thresholds()
    });

    let handle = rx.recv_timeout(std::time::Duration::from_secs(15)).unwrap();
    let (tx, rx) = mpsc::channel();
    handle.router().set_step_hook(Arc::new(move |alias| {
        let _ = tx.send((alias.to_string(), active_t1_thresholds()));
        if alias == "tuned" {
            panic!("test panic during tuned model step");
        }
    }));
    for alias in ["tuned", "untuned", "exact"] {
        let body = format!(r#"{{"model":"{alias}","prompt":"hi","max_tokens":1}}"#);
        let _ = http_req(handle.local_addr(), "POST", "/v1/completions", &body);
    }
    handle.shutdown();
    assert_eq!(server.join().unwrap(), outer);
    let observed: Vec<_> = rx.try_iter().collect();
    for (alias, want) in [
        ("exact", T1Thresholds::DEFAULT), ("untuned", T1Thresholds::DEFAULT), ("tuned", custom),
    ] {
        let matching: Vec<_> = observed.iter().filter(|(name, _)| name == alias).collect();
        assert!(!matching.is_empty(), "no inference observed for {alias}");
        assert!(matching.iter().all(|(_, actual)| *actual == want), "{alias}: {matching:?}");
    }
}
