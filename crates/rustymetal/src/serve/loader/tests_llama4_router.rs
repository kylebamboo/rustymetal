//! Router preload & dynamic-load shared-cap tests for Llama 4 `--paged-kv`.

use super::tests_llama4_fixtures::{write_l4_dense_gguf, write_l4_moe_gguf};
use super::*;

/// Router preload & dynamic `Router::load_model` tests for Llama 4 paged MoE GGUF at the
/// `9 MiB` / `4 MiB` boundary:
/// - Preload: `9 MiB` admits & loads streamed `HybridMoePool` with `bundle.memory_bytes == plan.total_bytes <= 9 MiB`
///   (even though raw packed weights + KV exceed `9 MiB`), while `4 MiB` refuses before loading weights.
/// - Dynamic load (no eviction): `12 MiB` budget with `3 MiB` pinned resident model leaves `9 MiB` headroom,
///   so `l4-moe` plans & loads `HybridMoePool` under the `9 MiB` per-model cap without evicting `"pin"`.
/// - Dynamic load (eviction-aware): `12 MiB` budget with `3 MiB` pinned + `5 MiB` unpinned (`4 MiB` free)
///   evicts ONLY `"evictable"`, re-plans against the post-eviction `9 MiB` headroom, and loads `l4-moe`.
/// - Dynamic load refusal: `4 MiB` budget returns HTTP `507 insufficient_memory` before allocating weights.
#[test]
fn llama4_paged_router_preload_and_dynamic_load_shared_cap() -> Result<()> {
    use crate::gguf::GgmlType;
    use crate::offload::OffloadRung;
    use crate::preflight::autotune::ModelByteInventory;
    use crate::serve::router::{ModelEntryConfig, ModelState, Router, RouterConfig};
    use crate::serve::{ServeConfig, serve_router_with_listener};
    use crate::{AttnImpl, Device, ExecMode};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::Duration;

    let tmp = crate::tmp_path::TmpPath::dir("loader-l4-router-cap", "case");
    let p_moe = tmp.join("llama4_moe_router.gguf");
    write_l4_moe_gguf(&p_moe, GgmlType::F32)?;
    let p_small = tmp.join("llama4_small_helper.gguf");
    write_l4_dense_gguf(&p_small, 4, 4, 2, 16, 64, 32, 4, GgmlType::F32)?;

    // Configure paged KV (~3.5-4.3 MiB) so `raw_packed_weights + kv > 9 MiB` while `HybridMoePool + kv <= 9 MiB`.
    let make_moe_entry = |alias: &str, preload: bool| {
        let mut e = ModelEntryConfig::from_serve(alias, Some(p_moe.clone()), ServeConfig {
            paged_kv: true,
            slots: 1,
            ctx_size: 512,
            prefill_chunk: 256,
            no_tune_profile: true,
            ..Default::default()
        });
        e.device = Device::Gpu;
        e.exec_mode = ExecMode::Exact;
        e.attn_impl = AttnImpl::Exact;
        e.preload = preload;
        e
    };

    let moe_entry = make_moe_entry("l4-moe", true);
    let raw_weights = ModelByteInventory::from_path(&p_moe)?.resident_weight_bytes;
    let plan_9m = estimate_model_bytes_for_budget(&moe_entry, None, Some(9 << 20))?;
    let res_9m = plan_9m
        .load_reserve
        .ok_or_else(|| Error::Internal("missing RouterPagedLoadReserve for Llama 4 paged GGUF".into()))?;
    assert_eq!(res_9m.budget_bytes, Some(9 << 20));
    assert!(
        raw_weights.saturating_add(res_9m.kv_bytes) > (9 << 20),
        "raw packed weights ({raw_weights}) + kv ({}) must exceed 9 MiB so streaming is required",
        res_9m.kv_bytes
    );
    assert!(
        plan_9m.total_bytes <= (9 << 20),
        "planned 9 MiB streamed working set ({}) must fit within 9 MiB",
        plan_9m.total_bytes
    );
    // Direct bundle load with the shared reserve must pick HybridMoePool and report exact planned accounting.
    let b_9m = load_model_bundle(&moe_entry, plan_9m.tune.clone(), None, false, Arc::new(|| {}), None, Some(res_9m), plan_9m.gguf.clone(), None)?;
    let (rung_9m, off_9m) = b_9m.model.moe_offload_info();
    assert_eq!(rung_9m, OffloadRung::HybridMoePool, "9 MiB router cap must allocate HybridMoePool");
    assert!(off_9m > 0, "9 MiB HybridMoePool must offload at least one MoE layer");
    assert_eq!(b_9m.memory_bytes, plan_9m.total_bytes, "bundle.memory_bytes must match planned admission bytes");
    drop(b_9m);

    // 1. Preload refusal at 4 MiB vs preload acceptance at 9 MiB via `serve_router_with_listener`.
    let l_4m = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_4m = RouterConfig { memory_budget_bytes: Some(4 << 20), ..Default::default() };
    assert!(
        serve_router_with_listener(l_4m, rcfg_4m, vec![make_moe_entry("l4-moe", true)], None).is_err(),
        "preload at 4 MiB must be refused before serving"
    );

    let l_9m = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_9m = RouterConfig { memory_budget_bytes: Some(9 << 20), ..Default::default() };
    let (tx_9m, rx_9m) = mpsc::channel();
    let e_9m = make_moe_entry("l4-moe", true);
    let t_9m = std::thread::spawn(move || serve_router_with_listener(l_9m, rcfg_9m, vec![e_9m], Some(tx_9m)));
    let handle_9m = rx_9m.recv_timeout(Duration::from_secs(30)).map_err(|e| Error::Internal(e.to_string()))?;
    handle_9m.shutdown();
    let (_, serve_res) = t_9m.join().map_err(|_| Error::Internal("9 MiB preload router thread panicked".into()))??;
    serve_res?;

    // Helper entry for pinned / evictable resident models with exact controlled router accounting.
    let make_helper = |alias: &str, pinned: bool, preload: bool, est_bytes: u64| {
        let mut e = ModelEntryConfig::from_serve(alias, Some(p_small.clone()), ServeConfig {
            paged_kv: true,
            slots: 1,
            ctx_size: 256,
            prefill_chunk: 64,
            no_tune_profile: true,
            ..Default::default()
        });
        e.device = Device::Cpu;
        e.exec_mode = ExecMode::Exact;
        e.pinned = pinned;
        e.preload = preload;
        e.estimated_bytes_override = Some(est_bytes);
        e
    };

    // 2. Dynamic load with a 3 MiB pinned resident model under a 12 MiB router budget (9 MiB headroom):
    //    must fit WITHOUT evicting "pin" and report exact 9 MiB-capped HybridMoePool accounting
    //    (whereas the full 12 MiB budget would admit AllResident).
    let plan_12m = estimate_model_bytes_for_budget(&moe_entry, None, Some(12 << 20))?;
    assert!(
        plan_12m.total_bytes > (9 << 20),
        "control: full 12 MiB cap ({}) must exceed 9 MiB headroom",
        plan_12m.total_bytes
    );
    let l_dyn = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let addr_dyn = l_dyn.local_addr().map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_dyn = RouterConfig { memory_budget_bytes: Some(12 << 20), ..Default::default() };
    let (tx_dyn, rx_dyn) = mpsc::channel();
    let models_dyn = vec![make_helper("pin", true, true, 3 << 20), make_moe_entry("l4-moe", false)];
    let t_dyn = std::thread::spawn(move || serve_router_with_listener(l_dyn, rcfg_dyn, models_dyn, Some(tx_dyn)));
    let h_dyn = rx_dyn.recv_timeout(Duration::from_secs(30)).map_err(|e| Error::Internal(e.to_string()))?;
    let (code, body) = router_http(addr_dyn, "POST", "/models/load", Some(r#"{"model":"l4-moe"}"#))?;
    assert_eq!(code, 200, "dynamic load with 9 MiB headroom failed: HTTP {code} {body}");
    let j = crate::json::parse(&body)?;
    assert_eq!(j.get("memory_bytes").and_then(|v| v.as_u64()), Some(plan_9m.total_bytes));
    let (m_code, m_body) = router_http(addr_dyn, "GET", "/v1/models", None)?;
    assert_eq!(m_code, 200);
    assert!(m_body.contains(r#""id":"pin""#) && m_body.contains(r#""state":"ready""#));
    h_dyn.shutdown();
    let (_, res_dyn) = t_dyn.join().map_err(|_| Error::Internal("dynamic router thread panicked".into()))??;
    res_dyn?;

    // 3. Dynamic load with eviction: 12 MiB budget, 3 MiB pinned + 5 MiB unpinned (only 4 MiB free).
    //    Loading "l4-moe" must evict ONLY "evictable", leaving "pin" Ready, and load "l4-moe"
    //    against the post-eviction 9 MiB headroom cap.
    let l_ev = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let addr_ev = l_ev.local_addr().map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_ev = RouterConfig { memory_budget_bytes: Some(12 << 20), ..Default::default() };
    let (tx_ev, rx_ev) = mpsc::channel();
    let models_ev = vec![
        make_helper("pin", true, true, 3 << 20),
        make_helper("evictable", false, true, 5 << 20),
        make_moe_entry("l4-moe", false),
    ];
    let t_ev = std::thread::spawn(move || serve_router_with_listener(l_ev, rcfg_ev, models_ev, Some(tx_ev)));
    let h_ev = rx_ev.recv_timeout(Duration::from_secs(30)).map_err(|e| Error::Internal(e.to_string()))?;
    let (code_ev, body_ev) = router_http(addr_ev, "POST", "/models/load", Some(r#"{"model":"l4-moe"}"#))?;
    assert_eq!(code_ev, 200, "eviction-aware dynamic load failed: HTTP {code_ev} {body_ev}");
    let j_ev = crate::json::parse(&body_ev)?;
    assert_eq!(j_ev.get("memory_bytes").and_then(|v| v.as_u64()), Some(plan_9m.total_bytes));
    let (_, m_ev_body) = router_http(addr_ev, "GET", "/v1/models", None)?;
    let list = crate::json::parse(&m_ev_body)?;
    let state_of = |id: &str| -> Option<String> {
        list.get("data")?.as_array()?.iter().find_map(|item| {
            (item.get("id")?.as_str()? == id)
                .then(|| item.get("rustymetal")?.get("state")?.as_str().map(str::to_owned))
                .flatten()
        })
    };
    assert_eq!(state_of("pin").as_deref(), Some("ready"), "pinned model must not be evicted");
    assert_eq!(state_of("evictable").as_deref(), Some("unloaded"), "unpinned model must be evicted");
    assert_eq!(state_of("l4-moe").as_deref(), Some("ready"), "l4-moe must be ready after eviction");
    h_ev.shutdown();
    let (_, res_ev) = t_ev.join().map_err(|_| Error::Internal("eviction router thread panicked".into()))??;
    res_ev?;

    // 4. Dynamic load refusal at 4 MiB total budget: returns HTTP 507 without allocating weights.
    let r_4m = Router::new(
        RouterConfig { memory_budget_bytes: Some(4 << 20), ..Default::default() },
        vec![make_moe_entry("l4-moe", false)],
    );
    match r_4m.load_model("l4-moe") {
        Err((507, "insufficient_memory", _)) => {}
        other => panic!("expected (507, insufficient_memory) at 4 MiB budget, got {other:?}"),
    }
    assert!(matches!(
        r_4m.get_handle("l4-moe").map(|h| h.state()),
        Some(ModelState::Unloaded)
    ));
    Ok(())
}

/// Deterministic preload and dynamic-load effective host-cap enforcement for dense CPU Llama 4
/// when `host_limit_override < total_bytes < router.memory_budget_bytes` (and eviction when
/// `total_bytes <= host_limit_override < router.memory_budget_bytes` with `used + total > host_limit`):
/// - (a) Preload fails with `Error::InvalidArgument` before tokenizer/weight loading.
/// - (b) Dynamic load with `used == 0` returns `(507, "insufficient_memory", _)`.
/// - (c) Dynamic load with an unpinned resident model returns `(507, "insufficient_memory", _)`
///   WITHOUT evicting the unpinned resident model.
/// - (d) When `total_bytes <= host_limit_override < router.memory_budget_bytes` and
///   `used + total_bytes > host_limit_override`, dynamic load evicts the unpinned resident model
///   and succeeds under the effective host cap.
#[test]
fn llama4_paged_router_dense_cpu_enforces_effective_host_cap() -> Result<()> {
    use crate::gguf::{GgmlType, Value};
    use crate::gguf_write::GgufWriter;
    use crate::serve::router::{ModelEntryConfig, ModelState, Router, RouterConfig};
    use crate::serve::{ServeConfig, serve_router_with_listener};
    use crate::{AttnImpl, Device, ExecMode};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::Duration;

    let tmp = crate::tmp_path::TmpPath::dir("loader-l4-router-host-cap", "case");
    // Header-only dense Llama 4 GGUF (zero tensors, NO tokenizer): reaching tokenizer/weight load
    // would return Error::Format / HTTP 500 instead of pre-load admission refusal / HTTP 507.
    let p_hdr = tmp.join("llama4_dense_hdr_only.gguf");
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), Value::U32(4)),
        ("llama4.context_length".into(), Value::U32(4096)),
        ("llama4.embedding_length".into(), Value::U32(256)),
        ("llama4.feed_forward_length".into(), Value::U32(512)),
        ("llama4.attention.head_count".into(), Value::U32(4)),
        ("llama4.attention.head_count_kv".into(), Value::U32(2)),
        ("llama4.attention.key_length".into(), Value::U32(64)),
        ("llama4.attention.value_length".into(), Value::U32(64)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), Value::U32(0)),
        ("llama4.rope.dimension_count".into(), Value::U32(64)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
    ];
    GgufWriter::new(std::fs::File::create(&p_hdr).map_err(|e| Error::Io(e.to_string()))?, &md, vec![])?.finish()?;

    let p_small = tmp.join("llama4_small_helper.gguf");
    write_l4_dense_gguf(&p_small, 4, 4, 2, 16, 64, 32, 4, GgmlType::F32)?;

    let make_hdr_entry = |alias: &str, preload: bool| {
        let mut e = ModelEntryConfig::from_serve(alias, Some(p_hdr.clone()), ServeConfig {
            paged_kv: true,
            slots: 1,
            ctx_size: 512,
            prefill_chunk: 256,
            no_tune_profile: true,
            ..Default::default()
        });
        e.device = Device::Cpu;
        e.exec_mode = ExecMode::Exact;
        e.attn_impl = AttnImpl::Exact;
        e.f32_residual = true;
        e.preload = preload;
        e
    };
    let make_helper = |alias: &str, pinned: bool, preload: bool, est_bytes: u64| {
        let mut e = ModelEntryConfig::from_serve(alias, Some(p_small.clone()), ServeConfig {
            paged_kv: true,
            slots: 1,
            ctx_size: 256,
            prefill_chunk: 64,
            no_tune_profile: true,
            ..Default::default()
        });
        e.device = Device::Cpu;
        e.exec_mode = ExecMode::Exact;
        e.pinned = pinned;
        e.preload = preload;
        e.estimated_bytes_override = Some(est_bytes);
        e
    };

    let router_budget = 64u64 << 20;
    let host_cap = 2u64 << 20;
    let hdr_entry = make_hdr_entry("l4-dense-hdr", true);
    let plan = estimate_model_bytes_for_router_budget(
        &hdr_entry,
        None,
        Some(router_budget),
        0,
        Some(host_cap),
    )?;
    assert!(
        plan.total_bytes > host_cap && plan.total_bytes < router_budget,
        "expected host_cap ({host_cap}) < total_bytes ({}) < router_budget ({router_budget})",
        plan.total_bytes
    );
    assert_eq!(plan.effective_limit(router_budget), host_cap);
    assert!(!plan.fits(router_budget));

    // (a) Preload must refuse before loading weights or tokenizer (not Error::Format).
    let l_pre = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_pre = RouterConfig {
        memory_budget_bytes: Some(router_budget),
        host_limit_override: Some(host_cap),
        ..Default::default()
    };
    match serve_router_with_listener(l_pre, rcfg_pre, vec![make_hdr_entry("l4-dense-hdr", true)], None) {
        Err(Error::InvalidArgument(msg)) => {
            assert!(
                msg.contains("exceeds router memory budget"),
                "expected preload budget refusal, got: {msg}"
            );
        }
        Err(other) => panic!("expected preload InvalidArgument budget refusal before tokenizer load, got Err({other:?})"),
        Ok(_) => panic!("expected preload InvalidArgument budget refusal before tokenizer load, got Ok(_)"),
    }

    // (b) Dynamic load with used == 0 must return (507, "insufficient_memory", _).
    let r_empty = Router::new(
        RouterConfig {
            memory_budget_bytes: Some(router_budget),
            host_limit_override: Some(host_cap),
            ..Default::default()
        },
        vec![make_hdr_entry("l4-dense-hdr", false)],
    );
    match r_empty.load_model("l4-dense-hdr") {
        Err((507, "insufficient_memory", _)) => {}
        other => panic!("expected (507, insufficient_memory) when used == 0, got {other:?}"),
    }
    assert!(matches!(
        r_empty.get_handle("l4-dense-hdr").map(|h| h.state()),
        Some(ModelState::Unloaded)
    ));

    // (c) Dynamic load with an unpinned resident model must return (507, "insufficient_memory", _)
    //     WITHOUT evicting the unpinned resident model.
    let l_noev = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let addr_noev = l_noev.local_addr().map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_noev = RouterConfig {
        memory_budget_bytes: Some(router_budget),
        host_limit_override: Some(host_cap),
        ..Default::default()
    };
    let (tx_noev, rx_noev) = mpsc::channel();
    let models_noev = vec![
        make_helper("unpinned", false, true, 1 << 20),
        make_hdr_entry("l4-dense-hdr", false),
    ];
    let t_noev = std::thread::spawn(move || serve_router_with_listener(l_noev, rcfg_noev, models_noev, Some(tx_noev)));
    let h_noev = rx_noev.recv_timeout(Duration::from_secs(30)).map_err(|e| Error::Internal(e.to_string()))?;
    let (code_noev, body_noev) = router_http(addr_noev, "POST", "/models/load", Some(r#"{"model":"l4-dense-hdr"}"#))?;
    assert_eq!(code_noev, 507, "expected HTTP 507 when total > host_cap, got {code_noev} {body_noev}");
    assert!(body_noev.contains("insufficient_memory"), "expected insufficient_memory body, got {body_noev}");
    let (_, list_noev) = router_http(addr_noev, "GET", "/v1/models", None)?;
    let parsed_noev = crate::json::parse(&list_noev)?;
    let state_of = |parsed: &crate::json::Json, id: &str| -> Option<String> {
        parsed.get("data")?.as_array()?.iter().find_map(|item| {
            (item.get("id")?.as_str()? == id)
                .then(|| item.get("rustymetal")?.get("state")?.as_str().map(str::to_owned))
                .flatten()
        })
    };
    assert_eq!(
        state_of(&parsed_noev, "unpinned").as_deref(),
        Some("ready"),
        "unpinned resident model must NOT be evicted when target exceeds host_cap"
    );
    assert_eq!(state_of(&parsed_noev, "l4-dense-hdr").as_deref(), Some("unloaded"));
    h_noev.shutdown();
    let (_, res_noev) = t_noev.join().map_err(|_| Error::Internal("host-cap no-evict thread panicked".into()))??;
    res_noev?;

    // (d) Eviction-to-fit host cap: when total_bytes <= host_cap_fit < router_budget and
    //     used + total_bytes > host_cap_fit (even though used + total_bytes < router_budget),
    //     dynamic load must evict the unpinned resident model and succeed.
    let mut small_target = ModelEntryConfig::from_serve("l4-dense-fit", Some(p_small.clone()), ServeConfig {
        paged_kv: true,
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 64,
        no_tune_profile: true,
        ..Default::default()
    });
    small_target.device = Device::Cpu;
    small_target.exec_mode = ExecMode::Exact;
    small_target.attn_impl = AttnImpl::Exact;
    small_target.preload = false;
    let plan_fit = estimate_model_bytes_for_router_budget(&small_target, None, Some(router_budget), 0, None)?;
    let host_cap_fit = plan_fit.total_bytes.saturating_add(1 << 20);
    let resident_used = host_cap_fit.saturating_sub(plan_fit.total_bytes / 2).max(1);
    assert!(resident_used.saturating_add(plan_fit.total_bytes) > host_cap_fit);
    assert!(resident_used.saturating_add(plan_fit.total_bytes) < router_budget);

    let l_ev = TcpListener::bind("127.0.0.1:0").map_err(|e| Error::Io(e.to_string()))?;
    let addr_ev = l_ev.local_addr().map_err(|e| Error::Io(e.to_string()))?;
    let rcfg_ev = RouterConfig {
        memory_budget_bytes: Some(router_budget),
        host_limit_override: Some(host_cap_fit),
        ..Default::default()
    };
    let (tx_ev, rx_ev) = mpsc::channel();
    let models_ev = vec![make_helper("unpinned", false, true, resident_used), small_target];
    let t_ev = std::thread::spawn(move || serve_router_with_listener(l_ev, rcfg_ev, models_ev, Some(tx_ev)));
    let h_ev = rx_ev.recv_timeout(Duration::from_secs(30)).map_err(|e| Error::Internal(e.to_string()))?;
    let (code_ev, body_ev) = router_http(addr_ev, "POST", "/models/load", Some(r#"{"model":"l4-dense-fit"}"#))?;
    assert_eq!(code_ev, 200, "eviction under host_cap failed: HTTP {code_ev} {body_ev}");
    let (_, list_ev) = router_http(addr_ev, "GET", "/v1/models", None)?;
    let parsed_ev = crate::json::parse(&list_ev)?;
    assert_eq!(
        state_of(&parsed_ev, "unpinned").as_deref(),
        Some("unloaded"),
        "unpinned model must be evicted to satisfy host_cap"
    );
    assert_eq!(state_of(&parsed_ev, "l4-dense-fit").as_deref(), Some("ready"));
    h_ev.shutdown();
    let (_, res_ev) = t_ev.join().map_err(|_| Error::Internal("host-cap evict thread panicked".into()))??;
    res_ev?;
    Ok(())
}

fn router_http(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String)> {
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::time::Duration;
    let mut s = TcpStream::connect(addr).map_err(|e| Error::Io(e.to_string()))?;
    s.set_read_timeout(Some(Duration::from_secs(60))).map_err(|e| Error::Io(e.to_string()))?;
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
    };
    s.write_all(req.as_bytes()).map_err(|e| Error::Io(e.to_string()))?;
    let mut buf = Vec::new();
    let _ = s.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf).into_owned();
    let (head, resp_body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(0);
    Ok((code, resp_body.to_string()))
}
