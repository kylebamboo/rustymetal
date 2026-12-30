//! `rustymetal status`: zero-crate loopback server status & `--watch` dashboard.
//!
//! Polls `GET /health`, `/props`, `/slots`, and `/metrics` over `std::net::TcpStream`,
//! sends `Authorization: Bearer <api_key>` when configured, handles `/metrics` HTTP `501`
//! gracefully, probes process physical footprint (`metal::host::pid_rusage`) with clean
//! `EPERM` fallback note, and honors `NO_COLOR`, non-TTY, and `install_interrupt_handler()`.

use crate::cli::config::{self, CliOverrides};
use crate::cli::http_client::{self, DEFAULT_TIMEOUT, HttpError, HttpResponse};
use kernels::metal::host::{self, HostError, PidRusage, SwapUsage};
use kernels::metal::sys;
use rustymetal::json::{self, Json};
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

const USAGE: &str =
    "usage: status [--host <HOST>] [--port <PORT>] [--api-key <KEY>] [--pid <PID>] [--watch] [--interval-ms <MS>] [--json]";

const HELP: &str = "\
rustymetal status — Live loopback status dashboard for a running rustymetal serve instance

usage:
  rustymetal status [options]

options:
  --host <HOST>          Server host (default: config / RUSTYMETAL_HOST / 127.0.0.1)
  --port <PORT>          Server port (default: config / RUSTYMETAL_PORT / 8080)
  --api-key <KEY>        Bearer token override (default: config / RUSTYMETAL_API_KEY)
  --pid <PID>            Optional serve PID for Darwin phys_footprint monitoring
  --watch                Continuously poll until Ctrl-C (SIGINT/SIGTERM)
  --interval-ms <MS>     Poll interval in milliseconds for --watch (default: 1000, min: 50)
  --json                 Emit structured JSON snapshot(s) on stdout
  -h, --help             Print this help and exit

Polls /health, /props, /slots, and /metrics over loopback TCP. Honors NO_COLOR and non-TTY.";

/// Verbatim TUI message when `GET /metrics` returns HTTP `501`.
pub const METRICS_DISABLED_TUI: &str = "metrics: disabled (start serve with --metrics)";

/// Verbatim stderr note when `proc_pid_rusage` fails with `EPERM`.
pub fn format_eperm_note(pid: i32) -> String {
    format!("status: note: process footprint unavailable for pid {pid} (EPERM)")
}

/// Summary of one server slot from `GET /slots`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotStatus {
    pub id: u64,
    pub is_processing: bool,
    pub n_ctx: u64,
    pub n_past: u64,
    pub n_decoded: u64,
}

/// Parsed Prometheus metrics subset from `GET /metrics`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParsedMetrics {
    pub prompt_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub kv_usage_ratio: Option<f64>,
    pub kv_tokens: Option<u64>,
    pub requests_processing: Option<u64>,
    pub requests_deferred: Option<u64>,
    pub requests_completed: Option<u64>,
    pub mtp_avg_accept_len: Option<f64>,
}

/// Complete status snapshot for a single poll cycle.
#[derive(Clone, Debug)]
pub struct StatusSnapshot {
    pub host: String,
    pub port: u16,
    pub healthy: bool,
    pub health_status: String,
    pub model_alias: Option<String>,
    pub exec_mode: Option<String>,
    pub n_ctx: Option<u64>,
    pub total_slots: usize,
    pub active_slots: usize,
    pub slots: Vec<SlotStatus>,
    pub metrics_enabled: bool,
    pub metrics: Option<ParsedMetrics>,
    pub pid: Option<i32>,
    pub pid_rusage: Option<PidRusage>,
    pub swap: Option<SwapUsage>,
    pub stderr_notes: Vec<String>,
}

/// Probe `pid` footprint via `probe_fn`, turning `HostError::PermissionDenied` into the
/// verbatim stderr note without failing the status poll.
pub fn probe_pid_footprint_with<F>(
    pid: Option<i32>,
    mut probe_fn: F,
) -> (Option<PidRusage>, Option<String>)
where
    F: FnMut(i32) -> Result<PidRusage, HostError>,
{
    let Some(p) = pid.filter(|&v| v > 0) else {
        return (None, None);
    };
    match probe_fn(p) {
        Ok(ru) => (Some(ru), None),
        Err(HostError::PermissionDenied) => (None, Some(format_eperm_note(p))),
        Err(_) => (None, None),
    }
}

fn discover_managed_pid() -> Option<i32> {
    let state_dir = if cfg!(windows) {
        crate::cli::daemon::optional_state_dir()?
    } else {
        std::env::var_os("XDG_STATE_HOME")
            .map(PathBuf::from)
            .filter(|p| !p.as_os_str().is_empty())
            .map(|d| d.join("rustymetal"))
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(PathBuf::from)
                    .filter(|p| !p.as_os_str().is_empty())
                    .map(|h| h.join(".local").join("state").join("rustymetal"))
            })?
    };
    let pid_file = state_dir.join("serve.pid");
    let text = fs::read_to_string(pid_file).ok()?;
    text.trim().parse::<i32>().ok().filter(|&p| p > 0)
}

fn parse_props(body: &str) -> (Option<String>, Option<String>, Option<u64>, Option<usize>) {
    let Ok(doc) = json::parse(body) else {
        return (None, None, None, None);
    };
    let alias = doc
        .get("model_alias")
        .and_then(Json::as_str)
        .map(String::from);
    let exec_mode = doc
        .get("exec_mode")
        .and_then(Json::as_str)
        .map(String::from);
    let n_ctx = doc
        .get("default_generation_settings")
        .and_then(|d| d.get("n_ctx"))
        .and_then(Json::as_u64);
    let total_slots = doc
        .get("total_slots")
        .and_then(Json::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    (alias, exec_mode, n_ctx, total_slots)
}

fn parse_slots(body: &str) -> Vec<SlotStatus> {
    let Ok(doc) = json::parse(body) else {
        return Vec::new();
    };
    let Some(arr) = doc.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let id = item.get("id").and_then(Json::as_u64).unwrap_or(0);
        let is_processing = item
            .get("is_processing")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let n_ctx = item.get("n_ctx").and_then(Json::as_u64).unwrap_or(0);
        let n_past = item.get("n_past").and_then(Json::as_u64).unwrap_or(0);
        let n_decoded = item.get("n_decoded").and_then(Json::as_u64).unwrap_or(0);
        out.push(SlotStatus {
            id,
            is_processing,
            n_ctx,
            n_past,
            n_decoded,
        });
    }
    out
}

fn parse_metrics_body(body: &str) -> ParsedMetrics {
    let samples = http_client::parse_prometheus_metrics(body);
    let find = |k: &str| http_client::find_metric(&samples, k);
    let find_u64 = |k: &str| find(k).filter(|&v| v >= 0.0).map(|v| v.round() as u64);
    ParsedMetrics {
        prompt_tok_s: find("rustymetal:prompt_tokens_seconds")
            .or_else(|| find("llamacpp:prompt_tokens_seconds")),
        decode_tok_s: find("rustymetal:predicted_tokens_seconds")
            .or_else(|| find("llamacpp:predicted_tokens_seconds")),
        kv_usage_ratio: find("rustymetal:kv_cache_usage_ratio")
            .or_else(|| find("llamacpp:kv_cache_usage_ratio")),
        kv_tokens: find_u64("rustymetal:kv_cache_tokens")
            .or_else(|| find_u64("llamacpp:kv_cache_tokens")),
        requests_processing: find_u64("rustymetal:requests_processing")
            .or_else(|| find_u64("llamacpp:requests_processing")),
        requests_deferred: find_u64("rustymetal:requests_deferred")
            .or_else(|| find_u64("llamacpp:requests_deferred")),
        requests_completed: find_u64("rustymetal:requests_completed_total")
            .or_else(|| find_u64("llamacpp:requests_completed_total")),
        mtp_avg_accept_len: find("rustymetal:mtp_avg_accept_len"),
    }
}

/// Poll `/health`, `/props`, `/slots`, and `/metrics` using caller-provided HTTP & PID probes.
pub fn poll_status_with<F, P>(
    host: &str,
    port: u16,
    pid: Option<i32>,
    swap: Option<SwapUsage>,
    mut fetch: F,
    probe_pid: P,
) -> Result<StatusSnapshot, String>
where
    F: FnMut(&str) -> Result<HttpResponse, HttpError>,
    P: FnMut(i32) -> Result<PidRusage, HostError>,
{
    let health = fetch("/health").map_err(|e| format!("cannot reach {host}:{port}: {e}"))?;
    if health.status == 401 || health.status == 403 {
        return Err(format!(
            "authentication failed (HTTP {}) on {host}:{port} — check api_key",
            health.status
        ));
    }
    let health_status = json::parse(&health.body)
        .ok()
        .and_then(|j| j.get("status").and_then(Json::as_str).map(String::from))
        .unwrap_or_else(|| format!("http-{}", health.status));
    let healthy = health.status == 200 && health_status == "ok";

    let (model_alias, exec_mode, n_ctx, props_slots) = match fetch("/props") {
        Ok(resp) if resp.status == 200 => parse_props(&resp.body),
        _ => (None, None, None, None),
    };

    let slots = match fetch("/slots") {
        Ok(resp) if resp.status == 200 => parse_slots(&resp.body),
        _ => Vec::new(),
    };
    let active_slots = slots.iter().filter(|s| s.is_processing).count();
    let total_slots = props_slots.unwrap_or(slots.len());

    let (metrics_enabled, metrics) = match fetch("/metrics") {
        Ok(resp) if resp.status == 200 => (true, Some(parse_metrics_body(&resp.body))),
        Ok(resp) if resp.status == 501 => (false, None),
        Ok(_) | Err(_) => (false, None),
    };

    let pid = pid.filter(|&v| v > 0);
    let mut stderr_notes = Vec::new();
    let (pid_rusage, eperm_note) = probe_pid_footprint_with(pid, probe_pid);
    if let Some(note) = eperm_note {
        stderr_notes.push(note);
    }

    Ok(StatusSnapshot {
        host: host.to_string(),
        port,
        healthy,
        health_status,
        model_alias,
        exec_mode,
        n_ctx,
        total_slots,
        active_slots,
        slots,
        metrics_enabled,
        metrics,
        pid,
        pid_rusage,
        swap,
        stderr_notes,
    })
}

/// Live poll against `host:port` over `std::net::TcpStream`.
pub fn poll_live(
    host: &str,
    port: u16,
    api_key: Option<&str>,
    pid: Option<i32>,
) -> Result<StatusSnapshot, String> {
    let swap = host::swap_usage();
    poll_status_with(
        host,
        port,
        pid,
        swap,
        |path| http_client::get(host, port, path, api_key, DEFAULT_TIMEOUT),
        host::pid_rusage,
    )
}

fn opt_str_json(s: Option<&str>) -> Json {
    s.map_or(Json::Null, |v| Json::String(v.to_string()))
}

fn opt_u64_json(v: Option<u64>) -> Json {
    v.map_or(Json::Null, Json::from_u64)
}

fn opt_f64_json(v: Option<f64>) -> Json {
    match v {
        Some(n) if n.is_finite() => json::parse(&format!("{n:.3}")).unwrap_or(Json::Null),
        _ => Json::Null,
    }
}

/// Render a [`StatusSnapshot`] as strict RFC 8259 JSON.
pub fn render_json(s: &StatusSnapshot) -> String {
    let slots_arr: Vec<Json> = s
        .slots
        .iter()
        .map(|sl| {
            Json::Object(vec![
                ("id".into(), Json::from_u64(sl.id)),
                ("is_processing".into(), Json::Bool(sl.is_processing)),
                ("n_ctx".into(), Json::from_u64(sl.n_ctx)),
                ("n_past".into(), Json::from_u64(sl.n_past)),
                ("n_decoded".into(), Json::from_u64(sl.n_decoded)),
            ])
        })
        .collect();

    let metrics_json = match &s.metrics {
        Some(m) => Json::Object(vec![
            ("prompt_tok_s".into(), opt_f64_json(m.prompt_tok_s)),
            ("decode_tok_s".into(), opt_f64_json(m.decode_tok_s)),
            ("kv_usage_ratio".into(), opt_f64_json(m.kv_usage_ratio)),
            ("kv_tokens".into(), opt_u64_json(m.kv_tokens)),
            ("requests_processing".into(), opt_u64_json(m.requests_processing)),
            ("requests_deferred".into(), opt_u64_json(m.requests_deferred)),
            ("requests_completed".into(), opt_u64_json(m.requests_completed)),
            ("mtp_avg_accept_len".into(), opt_f64_json(m.mtp_avg_accept_len)),
        ]),
        None => Json::Null,
    };

    let proc_json = match (s.pid.and_then(|p| u64::try_from(p).ok()), s.pid_rusage) {
        (Some(pid), Some(ru)) => Json::Object(vec![
            ("pid".into(), Json::from_u64(pid)),
            ("phys_footprint_bytes".into(), Json::from_u64(ru.phys_footprint)),
            ("peak_phys_footprint_bytes".into(), opt_u64_json(ru.peak_phys_footprint)),
            ("resident_size_bytes".into(), Json::from_u64(ru.resident_size)),
        ]),
        (Some(pid), None) => Json::Object(vec![
            ("pid".into(), Json::from_u64(pid)),
            ("phys_footprint_bytes".into(), Json::Null),
            ("peak_phys_footprint_bytes".into(), Json::Null),
            ("resident_size_bytes".into(), Json::Null),
        ]),
        _ => Json::Null,
    };

    Json::Object(vec![
        ("host".into(), Json::String(s.host.clone())),
        ("port".into(), Json::from_u64(u64::from(s.port))),
        ("healthy".into(), Json::Bool(s.healthy)),
        ("health_status".into(), Json::String(s.health_status.clone())),
        ("model_alias".into(), opt_str_json(s.model_alias.as_deref())),
        ("exec_mode".into(), opt_str_json(s.exec_mode.as_deref())),
        ("n_ctx".into(), opt_u64_json(s.n_ctx)),
        ("total_slots".into(), Json::from_u64(s.total_slots as u64)),
        ("active_slots".into(), Json::from_u64(s.active_slots as u64)),
        ("slots".into(), Json::Array(slots_arr)),
        ("metrics_enabled".into(), Json::Bool(s.metrics_enabled)),
        ("metrics".into(), metrics_json),
        ("process".into(), proc_json),
        ("swap_used_bytes".into(), opt_u64_json(s.swap.map(|sw| sw.used_bytes))),
        ("swap_total_bytes".into(), opt_u64_json(s.swap.map(|sw| sw.total_bytes))),
    ])
    .to_json()
}

/// Determine whether ANSI colors are permitted (false if `NO_COLOR` is set or stdout is not a TTY).
pub fn use_color(no_color_env: bool, is_tty: bool) -> bool {
    !no_color_env && is_tty
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
}

/// Render human-readable terminal view (strictly ANSI-free when `color == false`).
pub fn render_text(s: &StatusSnapshot, color: bool) -> String {
    let (bold, green, yellow, reset) = if color {
        ("\x1b[1m", "\x1b[32m", "\x1b[33m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };
    let mut out = String::new();
    let health_badge = if s.healthy {
        format!("{green}OK{reset}")
    } else {
        format!("{yellow}{}{reset}", s.health_status)
    };
    out.push_str(&format!(
        "{bold}rustymetal status{reset}  http://{}:{}  [{}]\n",
        s.host, s.port, health_badge
    ));
    let alias = s.model_alias.as_deref().unwrap_or("(unknown)");
    let mode = s.exec_mode.as_deref().unwrap_or("?");
    let ctx = s
        .n_ctx
        .map_or_else(|| "?".to_string(), |n| n.to_string());
    out.push_str(&format!(
        "  model:   {alias}  (exec_mode: {mode}, ctx: {ctx})\n"
    ));
    out.push_str(&format!(
        "  slots:   {}/{} active\n",
        s.active_slots, s.total_slots
    ));
    for sl in &s.slots {
        let state = if sl.is_processing { "busy" } else { "idle" };
        out.push_str(&format!(
            "    slot {}: {:<4}  kv {}/{}  decoded {}\n",
            sl.id, state, sl.n_past, sl.n_ctx, sl.n_decoded
        ));
    }

    if s.metrics_enabled {
        if let Some(m) = &s.metrics {
            let pp = m
                .prompt_tok_s
                .map_or_else(|| "n/a".into(), |v| format!("{v:.1} tok/s"));
            let tg = m
                .decode_tok_s
                .map_or_else(|| "n/a".into(), |v| format!("{v:.1} tok/s"));
            let kv = m
                .kv_usage_ratio
                .map_or_else(|| "n/a".into(), |v| format!("{:.1}%", v * 100.0));
            let done = m.requests_completed.unwrap_or(0);
            let queued = m.requests_deferred.unwrap_or(0);
            out.push_str(&format!(
                "  metrics: prefill {pp} | decode {tg} | kv {kv} | completed {done} | queued {queued}\n"
            ));
        }
    } else {
        out.push_str(&format!("  {METRICS_DISABLED_TUI}\n"));
    }

    if let (Some(pid), Some(ru)) = (s.pid, s.pid_rusage) {
        let peak = ru
            .peak_phys_footprint
            .map_or_else(|| "n/a".into(), fmt_mib);
        out.push_str(&format!(
            "  memory:  pid {pid} phys_footprint {} (peak {peak})\n",
            fmt_mib(ru.phys_footprint)
        ));
    }
    if let Some(sw) = s.swap {
        out.push_str(&format!(
            "  swap:    {} used / {} total\n",
            fmt_mib(sw.used_bytes),
            fmt_mib(sw.total_bytes)
        ));
    }
    out
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn fail(msg: &str) -> ! {
    if msg.starts_with("status:") {
        eprintln!("{msg}");
    } else {
        eprintln!("status: {msg}");
    }
    std::process::exit(1);
}

pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let mut host_cli: Option<String> = None;
    let mut port_cli: Option<u16> = None;
    let mut api_key_cli: Option<String> = None;
    let mut pid_cli: Option<i32> = None;
    let mut watch = false;
    let mut interval_ms: u64 = 1000;
    let mut as_json = false;

    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        let (flag, inline) = match arg.split_once('=') {
            Some((f, v)) => (f.to_string(), Some(v.to_string())),
            None => (arg, None),
        };
        match flag.as_str() {
            "--watch" if inline.is_none() => watch = true,
            "--json" if inline.is_none() => as_json = true,
            "--host" => {
                let Some(v) = inline.or_else(|| it.next()).filter(|s| !s.is_empty()) else {
                    usage();
                };
                host_cli = Some(v);
            }
            "--port" => {
                let Some(v) = inline.or_else(|| it.next()) else {
                    usage();
                };
                let Some(p) = v.parse::<u16>().ok().filter(|&p| p > 0) else {
                    usage();
                };
                port_cli = Some(p);
            }
            "--api-key" => {
                let Some(v) = inline.or_else(|| it.next()).filter(|s| !s.is_empty()) else {
                    usage();
                };
                api_key_cli = Some(v);
            }
            "--pid" => {
                let Some(v) = inline.or_else(|| it.next()) else {
                    usage();
                };
                let Some(p) = v.parse::<i32>().ok().filter(|&p| p > 0) else {
                    usage();
                };
                pid_cli = Some(p);
            }
            "--interval-ms" => {
                let Some(v) = inline.or_else(|| it.next()) else {
                    usage();
                };
                let Some(ms) = v.parse::<u64>().ok().filter(|&n| n >= 50) else {
                    usage();
                };
                interval_ms = ms;
            }
            _ => usage(),
        }
    }

    let resolved = config::load_resolved(&CliOverrides {
        host: host_cli,
        port: port_cli,
        api_key: api_key_cli,
        ..CliOverrides::default()
    })
    .unwrap_or_else(|e| fail(&e));

    let pid = pid_cli.or_else(discover_managed_pid);
    let no_color = std::env::var_os("NO_COLOR").is_some();
    let is_tty = std::io::stdout().is_terminal();
    let color = use_color(no_color, is_tty);

    if !watch {
        let snap = poll_live(&resolved.host, resolved.port, resolved.api_key.as_deref(), pid)
            .unwrap_or_else(|e| fail(&e));
        for note in &snap.stderr_notes {
            eprintln!("{note}");
        }
        if as_json {
            println!("{}", render_json(&snap));
        } else {
            print!("{}", render_text(&snap, color));
        }
        return;
    }

    sys::install_interrupt_handler();
    let mut printed_eperm = false;
    loop {
        match poll_live(&resolved.host, resolved.port, resolved.api_key.as_deref(), pid) {
            Ok(snap) => {
                if !printed_eperm {
                    for note in &snap.stderr_notes {
                        eprintln!("{note}");
                        printed_eperm = true;
                    }
                }
                if as_json {
                    println!("{}", render_json(&snap));
                } else {
                    if color {
                        print!("\x1b[2J\x1b[H");
                    }
                    print!("{}", render_text(&snap, color));
                    let _ = std::io::stdout().flush();
                }
            }
            Err(e) => {
                eprintln!("status: {e}");
            }
        }
        let mut remaining = interval_ms;
        while remaining > 0 {
            if sys::interrupt_requested() {
                return;
            }
            let step = remaining.min(50);
            thread::sleep(Duration::from_millis(step));
            remaining -= step;
        }
        if sys::interrupt_requested() {
            return;
        }
    }
}
