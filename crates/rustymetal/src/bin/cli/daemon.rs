//! `rustymetal daemon <start|stop|status|restart|logs>` (aliases `up`/`down`):
//! managed background `rustymetal serve` lifecycle with `0o700`/`0o600` state files,
//! env-only `RUSTYMETAL_API_KEY` delivery, non-loopback unauthenticated bind refusal,
//! and `start_abstime` + `proc_name` PID-reuse verification.

use crate::cli::config::{self, CliOverrides};
use crate::cli::models;
use kernels::metal::host::{self, HostError, PidRusage};
use rustymetal::json::{self, Json};
use rustymetal::preflight;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::Write;
use std::net::IpAddr;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub const EXPECTED_PROC_NAME: &str = "rustymetal";
const DEFAULT_STOP_TIMEOUT_MS: u64 = 5_000;
const DEFAULT_LOG_LINES: usize = 50;
use kernels::metal::sys::O_NOFOLLOW;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const USAGE: &str = "usage: daemon <start|stop|status|restart|logs> [options]";
const START_USAGE: &str = "usage: daemon start [<model>] [--host <H>] [--port <P>] [--alias <A>] [--ctx-size <N>] [--slots <N|auto>] [--api-key <K>] [--allow-unauthenticated-bind] [--models-dir <D>] [--dry-run] [--json] [-- <serve-args...>]";
const STOP_USAGE: &str = "usage: daemon stop [--timeout-ms <MS>] [--json]";
const STATUS_USAGE: &str = "usage: daemon status [--json]";
const RESTART_USAGE: &str = "usage: daemon restart [<model>] [start-options...]";
const LOGS_USAGE: &str = "usage: daemon logs [--lines <N>]";

const HELP: &str = "\
rustymetal daemon — Manage a background rustymetal serve process

usage:
  rustymetal daemon <start|stop|status|restart|logs> [options]
  rustymetal up [<model>] [start-options...]
  rustymetal down [--timeout-ms <MS>] [--json]

subcommands:
  start    Start managed serve with --metrics (RUSTYMETAL_API_KEY via env only)
  stop     Verify start_abstime + proc_name and send SIGTERM
  status   Verify PID identity and print daemon state (clears stale state)
  restart  Stop any running daemon and start a fresh one
  logs     Print recent lines from serve.log";

const START_HELP: &str = "\
rustymetal daemon start — Start a managed background rustymetal serve daemon

usage:
  rustymetal daemon start [<model>] [options] [-- <serve-args...>]

options:
  -m, --model <MODEL>          Model path, filename, stem, or catalog slug
  --host <HOST> / -p, --port <P> Bind host (default 127.0.0.1) and port (default 8080)
  --alias <A> --ctx-size <N> --slots/--parallel <N|auto>  Forwarded to serve
  --api-key <KEY>              Bearer key (passed via RUSTYMETAL_API_KEY env only, never argv)
  --allow-unauthenticated-bind Allow non-loopback --host without an API key
  --models-dir <DIR>           Override local models directory
  --dry-run / --json / -h, --help Dry-run plan, JSON output, or help";

const STOP_HELP: &str = "rustymetal daemon stop\n\nusage:\n  rustymetal daemon stop [--timeout-ms <MS>] [--json]";
const STATUS_HELP: &str = "rustymetal daemon status\n\nusage:\n  rustymetal daemon status [--json]";
const RESTART_HELP: &str = "rustymetal daemon restart\n\nusage:\n  rustymetal daemon restart [<model>] [start-options...]";
const LOGS_HELP: &str = "rustymetal daemon logs\n\nusage:\n  rustymetal daemon logs [-n|--lines <N>]";

/// Verbatim stderr note emitted when `serve.pid` / `serve.json` fails identity verification.
pub fn format_stale_pid_note(pid: i32) -> String {
    format!("daemon: note: stale serve.pid ({pid}) start_abstime mismatch; cleared state")
}

/// Verbatim stderr refusal emitted (exit `2`) for non-loopback binds without an API key.
pub fn format_non_loopback_refusal(host: &str) -> String {
    format!(
        "daemon: REFUSED: non-loopback bind '{host}' without api_key (pass --allow-unauthenticated-bind to override)"
    )
}

/// Persisted state stored in `serve.json` (`0o600`). Never stores plaintext `api_key`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DaemonState {
    pub pid: i32,
    pub start_abstime: u64,
    pub host: String,
    pub port: u16,
    pub model: String,
    pub api_key_set: bool,
}

/// Validated `rustymetal serve` spawn specification (argv never contains `--api-key`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeSpawnSpec {
    pub host: String,
    pub port: u16,
    pub model: String,
    pub args: Vec<String>,
    pub env_api_key: Option<String>,
    pub api_key_set: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyStatus {
    Running(PidRusage),
    Stale { pid: i32 },
    PermissionDenied { pid: i32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CheckedState {
    Running { state: DaemonState, rusage: PidRusage },
    Stopped { stale_note: Option<String> },
    Unverifiable { state: DaemonState, note: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StopOutcome {
    Stopped { pid: i32, signaled: bool, stale_note: Option<String> },
    AlreadyStopped { stale_note: Option<String> },
}

enum LoadedState {
    Full(DaemonState),
    Incomplete { pid: i32 },
}

/// Default daemon state directory: `$XDG_STATE_HOME/rustymetal` or `$HOME/.local/state/rustymetal`.
pub fn state_dir() -> PathBuf {
    let xdg = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from).filter(|p| !p.as_os_str().is_empty());
    let home = std::env::var_os("HOME").map(PathBuf::from).filter(|p| !p.as_os_str().is_empty());
    state_dir_from(xdg.as_deref(), home.as_deref())
}

pub fn state_dir_from(xdg_state_home: Option<&Path>, home: Option<&Path>) -> PathBuf {
    if let Some(xdg) = xdg_state_home {
        return xdg.join("rustymetal");
    }
    if let Some(h) = home {
        return h.join(".local").join("state").join("rustymetal");
    }
    PathBuf::from(".local").join("state").join("rustymetal")
}

/// True when `host` is syntactically a loopback address (`127.0.0.0/8`, `::1`, `localhost`).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().trim_start_matches('[').trim_end_matches(']');
    trimmed.eq_ignore_ascii_case("localhost") || trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Enforce loopback-by-default bind policy. Returns `Err(refusal)` (exit `2`) when refusing.
pub fn check_bind_policy(
    host: &str,
    api_key: Option<&str>,
    allow_unauthenticated_bind: bool,
) -> Result<(), String> {
    if !is_loopback_host(host) && !api_key.is_some_and(|k| !k.is_empty()) && !allow_unauthenticated_bind {
        return Err(format_non_loopback_refusal(host));
    }
    Ok(())
}

/// Build validated `serve` argv + env spec. Never places `--api-key` or secret on argv.
#[allow(clippy::too_many_arguments)]
pub fn build_serve_spawn_spec(
    host: &str,
    port: u16,
    model: &str,
    alias: Option<&str>,
    ctx_size: Option<u64>,
    slots: Option<&str>,
    extra_args: &[String],
    api_key: Option<String>,
    allow_unauthenticated_bind: bool,
) -> Result<ServeSpawnSpec, String> {
    let env_api_key = api_key.filter(|k| !k.is_empty());
    check_bind_policy(host, env_api_key.as_deref(), allow_unauthenticated_bind)?;
    for arg in extra_args {
        let flag = arg.split_once('=').map_or(arg.as_str(), |(f, _)| f);
        match flag {
            "--api-key" => return Err("daemon: REFUSED: do not pass --api-key after '--' (kept off argv)".into()),
            "--models-config" => {
                return Err("daemon: REFUSED: --models-config is not supported in single-model daemon mode".into());
            }
            "--host" | "-p" | "--port" | "--alias" | "--ctx-size" | "-c" | "--slots" | "-np"
            | "--parallel" | "-m" | "--model" => {
                return Err(format!("daemon: REFUSED: pass '{arg}' before '--' so bind policy and state stay enforced"));
            }
            _ => {}
        }
    }
    let mut args = vec![
        "serve".into(), "--metrics".into(), "--host".into(), host.into(), "--port".into(), port.to_string(),
    ];
    if let Some(a) = alias.filter(|s| !s.is_empty()) {
        args.extend(["--alias".into(), a.into()]);
    }
    if let Some(c) = ctx_size {
        args.extend(["--ctx-size".into(), c.to_string()]);
    }
    if let Some(s) = slots.filter(|v| !v.is_empty()) {
        args.extend(["--slots".into(), s.into()]);
    }
    args.extend(extra_args.iter().cloned());
    args.push(model.into());
    let api_key_set = env_api_key.is_some();
    Ok(ServeSpawnSpec { host: host.into(), port, model: model.into(), args, env_api_key, api_key_set })
}

/// Format startup line written to `serve.log` (never contains plaintext `api_key`).
pub fn format_startup_log_line(spec: &ServeSpawnSpec, pid: i32) -> String {
    format!(
        "[daemon] started rustymetal serve pid={pid} host={} port={} model={} api_key_set={}\n",
        spec.host, spec.port, spec.model, spec.api_key_set
    )
}

fn ensure_state_dir(dir: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!("daemon: unsafe state directory {}", dir.display()));
        }
    } else {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("daemon: cannot create {}: {e}", dir.display()))?;
    }
    fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("daemon: cannot chmod 0700 {}: {e}", dir.display()))
}

fn atomic_write_0600(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    ensure_state_dir(parent)?;
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("daemon: refusing to overwrite symlink {}", path.display()));
    }
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("state");
    let tmp = parent.join(format!(".{name}.tmp.{}.{}", std::process::id(), TMP_SEQ.fetch_add(1, Ordering::Relaxed)));
    let mut f = OpenOptions::new().write(true).create_new(true).mode(0o600).custom_flags(O_NOFOLLOW).open(&tmp)
        .map_err(|e| format!("daemon: cannot create {}: {e}", tmp.display()))?;
    let res = f.set_permissions(fs::Permissions::from_mode(0o600)).and_then(|()| f.write_all(bytes)).and_then(|()| f.sync_all());
    drop(f);
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("daemon: write failed for {}: {e}", tmp.display()));
    }
    fs::rename(&tmp, path).map_err(|e| { let _ = fs::remove_file(&tmp); format!("daemon: rename failed: {e}") })
}

/// Open (or create) `serve.log` with `0o600` permissions inside `dir` (`0o700`).
pub fn open_log_file(dir: &Path) -> Result<fs::File, String> {
    ensure_state_dir(dir)?;
    let log_path = dir.join("serve.log");
    if fs::symlink_metadata(&log_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("daemon: refusing symlink log file {}", log_path.display()));
    }
    let f = OpenOptions::new().create(true).append(true).mode(0o600).custom_flags(O_NOFOLLOW).open(&log_path)
        .map_err(|e| format!("daemon: cannot open {}: {e}", log_path.display()))?;
    f.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("daemon: cannot chmod 0600 {}: {e}", log_path.display()))?;
    Ok(f)
}

fn state_json_fields(state: &DaemonState) -> Vec<(String, Json)> {
    vec![
        ("pid".into(), Json::from_u64(state.pid.max(0) as u64)),
        ("start_abstime".into(), Json::from_u64(state.start_abstime)),
        ("host".into(), Json::String(state.host.clone())),
        ("port".into(), Json::from_u64(u64::from(state.port))),
        ("model".into(), Json::String(state.model.clone())),
        ("api_key_set".into(), Json::Bool(state.api_key_set)),
    ]
}

pub fn format_state_json(state: &DaemonState) -> String {
    let fields = state_json_fields(state);
    let mut out = String::from("{\n");
    for (i, (k, v)) in fields.iter().enumerate() {
        out.push_str("  ");
        json::write_string(k, &mut out);
        out.push_str(": ");
        out.push_str(&v.to_json());
        if i + 1 < fields.len() { out.push(','); }
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

pub fn parse_state_json(text: &str) -> Result<DaemonState, String> {
    let doc = json::parse(text).map_err(|e| format!("daemon: invalid serve.json: {e}"))?;
    let pid_u = doc.get("pid").and_then(Json::as_u64).ok_or_else(|| "daemon: missing pid".to_string())?;
    let pid = i32::try_from(pid_u).map_err(|_| "daemon: pid out of range".to_string())?;
    let start_abstime = doc.get("start_abstime").and_then(Json::as_u64).ok_or_else(|| "daemon: missing start_abstime".to_string())?;
    let host = doc.get("host").and_then(Json::as_str).ok_or_else(|| "daemon: missing host".to_string())?.to_string();
    let port_u = doc.get("port").and_then(Json::as_u64).ok_or_else(|| "daemon: missing port".to_string())?;
    let port = u16::try_from(port_u).map_err(|_| "daemon: port out of range".to_string())?;
    let model = doc.get("model").and_then(Json::as_str).ok_or_else(|| "daemon: missing model".to_string())?.to_string();
    let api_key_set = doc.get("api_key_set").and_then(Json::as_bool).ok_or_else(|| "daemon: missing api_key_set".to_string())?;
    Ok(DaemonState { pid, start_abstime, host, port, model, api_key_set })
}

/// Atomically persist `serve.json` and `serve.pid` (`0o600`) in `dir` (`0o700`).
pub fn write_state(dir: &Path, state: &DaemonState) -> Result<(), String> {
    ensure_state_dir(dir)?;
    atomic_write_0600(&dir.join("serve.json"), format_state_json(state).as_bytes())?;
    atomic_write_0600(&dir.join("serve.pid"), format!("{}\n", state.pid).as_bytes())
}

pub fn clear_state(dir: &Path) {
    let _ = fs::remove_file(dir.join("serve.pid"));
    let _ = fs::remove_file(dir.join("serve.json"));
}

fn load_state(dir: &Path) -> Option<LoadedState> {
    let (json_path, pid_path) = (dir.join("serve.json"), dir.join("serve.pid"));
    let (j_ex, p_ex) = (fs::symlink_metadata(&json_path).is_ok(), fs::symlink_metadata(&pid_path).is_ok());
    if !j_ex && !p_ex {
        return None;
    }
    let pid_file = fs::read_to_string(&pid_path).ok().and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(0);
    if let Ok(text) = fs::read_to_string(&json_path)
        && let Ok(state) = parse_state_json(&text)
    {
        if p_ex && pid_file != state.pid {
            return Some(LoadedState::Incomplete { pid: pid_file });
        }
        return Some(LoadedState::Full(state));
    }
    Some(LoadedState::Incomplete { pid: pid_file })
}

/// Verify a saved [`DaemonState`] against live `pid_rusage` + `proc_name` probes.
pub fn verify_daemon_with<R, N>(state: &DaemonState, mut rusage_fn: R, mut name_fn: N) -> VerifyStatus
where
    R: FnMut(i32) -> Result<PidRusage, HostError>,
    N: FnMut(i32) -> Option<String>,
{
    if state.pid <= 1 || state.start_abstime == 0 {
        return VerifyStatus::Stale { pid: state.pid };
    }
    match rusage_fn(state.pid) {
        Ok(ru) if ru.start_abstime == state.start_abstime => {
            if name_fn(state.pid).as_deref() == Some(EXPECTED_PROC_NAME) {
                VerifyStatus::Running(ru)
            } else {
                VerifyStatus::Stale { pid: state.pid }
            }
        }
        Ok(_) => VerifyStatus::Stale { pid: state.pid },
        Err(HostError::PermissionDenied) => VerifyStatus::PermissionDenied { pid: state.pid },
        Err(_) => VerifyStatus::Stale { pid: state.pid },
    }
}

/// Check state directory, clearing stale `serve.{pid,json}` automatically without signaling.
pub fn check_and_clean_state_with<R, N>(dir: &Path, rusage_fn: R, name_fn: N) -> CheckedState
where
    R: FnMut(i32) -> Result<PidRusage, HostError>,
    N: FnMut(i32) -> Option<String>,
{
    let Some(loaded) = load_state(dir) else {
        return CheckedState::Stopped { stale_note: None };
    };
    match loaded {
        LoadedState::Incomplete { pid } => {
            clear_state(dir);
            CheckedState::Stopped { stale_note: Some(format_stale_pid_note(pid)) }
        }
        LoadedState::Full(state) => match verify_daemon_with(&state, rusage_fn, name_fn) {
            VerifyStatus::Running(rusage) => CheckedState::Running { state, rusage },
            VerifyStatus::Stale { pid } => {
                clear_state(dir);
                CheckedState::Stopped { stale_note: Some(format_stale_pid_note(pid)) }
            }
            VerifyStatus::PermissionDenied { pid } => CheckedState::Unverifiable {
                state,
                note: format!("daemon: cannot verify pid {pid} (EPERM); not signaling"),
            },
        },
    }
}

/// Stop the daemon using injectable host probes/signaler (live code passes `metal::host::*`).
pub fn stop_daemon_with<R, N, S>(
    dir: &Path,
    timeout: Duration,
    mut rusage_fn: R,
    mut name_fn: N,
    mut signal_fn: S,
) -> Result<StopOutcome, String>
where
    R: FnMut(i32) -> Result<PidRusage, HostError>,
    N: FnMut(i32) -> Option<String>,
    S: FnMut(i32, u64, &str) -> Result<(), HostError>,
{
    match check_and_clean_state_with(dir, &mut rusage_fn, &mut name_fn) {
        CheckedState::Stopped { stale_note } => Ok(StopOutcome::AlreadyStopped { stale_note }),
        CheckedState::Unverifiable { note, .. } => Err(note),
        CheckedState::Running { state, .. } => {
            match signal_fn(state.pid, state.start_abstime, EXPECTED_PROC_NAME) {
                Ok(()) => {}
                Err(HostError::IdentityMismatch | HostError::NoSuchProcess | HostError::InvalidPid) => {
                    clear_state(dir);
                    return Ok(StopOutcome::AlreadyStopped {
                        stale_note: Some(format_stale_pid_note(state.pid)),
                    });
                }
                Err(e) => return Err(format!("daemon: failed to signal pid {}: {e}", state.pid)),
            }
            let deadline = Instant::now() + timeout;
            loop {
                let gone = match rusage_fn(state.pid) {
                    Ok(ru) => ru.start_abstime != state.start_abstime,
                    Err(HostError::NoSuchProcess | HostError::InvalidPid) => true,
                    Err(_) => false,
                };
                if gone {
                    clear_state(dir);
                    return Ok(StopOutcome::Stopped { pid: state.pid, signaled: true, stale_note: None });
                }
                if Instant::now() >= deadline {
                    return Err(format!("daemon: timed out waiting for pid {} to exit", state.pid));
                }
                thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn usage(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2);
}

fn fail(msg: &str) -> ! {
    if msg.starts_with("daemon:") { eprintln!("{msg}"); } else { eprintln!("daemon: {msg}"); }
    std::process::exit(1);
}

fn refuse(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2);
}

#[derive(Default)]
struct StartOpts {
    model: Option<String>,
    host: Option<String>,
    port: Option<u16>,
    alias: Option<String>,
    ctx_size: Option<u64>,
    slots: Option<String>,
    api_key: Option<String>,
    allow_unauthenticated_bind: bool,
    models_dir: Option<String>,
    dry_run: bool,
    as_json: bool,
    extra_args: Vec<String>,
}

fn parse_start_opts(args: &[String], usage_str: &str) -> StartOpts {
    let (mut o, mut i) = (StartOpts::default(), 0);
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" { o.extra_args.extend(args[i + 1..].iter().cloned()); break; }
        if !a.starts_with('-') {
            if o.model.is_some() { usage(usage_str); }
            o.model = Some(a.into()); i += 1; continue;
        }
        let (flag, inline) = a.split_once('=').map_or((a, None), |(f, v)| (f, Some(v)));
        let next = |idx: &mut usize| -> String {
            let v = inline.map(str::to_string).unwrap_or_else(|| { *idx += 1; args.get(*idx).cloned().unwrap_or_else(|| usage(usage_str)) });
            if v.is_empty() { usage(usage_str); }
            v
        };
        match flag {
            "-m" | "--model" if o.model.is_none() => o.model = Some(next(&mut i)),
            "--host" => o.host = Some(next(&mut i)),
            "-p" | "--port" => o.port = Some(next(&mut i).parse::<u16>().ok().filter(|&p| p > 0).unwrap_or_else(|| usage(usage_str))),
            "--alias" => o.alias = Some(next(&mut i)),
            "-c" | "--ctx-size" => o.ctx_size = Some(next(&mut i).parse::<u64>().ok().filter(|&n| n >= 2).unwrap_or_else(|| usage(usage_str))),
            "-np" | "--slots" | "--parallel" => o.slots = Some(next(&mut i)),
            "--api-key" => o.api_key = Some(next(&mut i)),
            "--models-dir" => o.models_dir = Some(next(&mut i)),
            "--allow-unauthenticated-bind" if inline.is_none() => o.allow_unauthenticated_bind = true,
            "--dry-run" if inline.is_none() => o.dry_run = true,
            "--json" if inline.is_none() => o.as_json = true,
            _ => usage(usage_str),
        }
        i += 1;
    }
    o
}

fn prepare_start(args: &[String], usage_str: &str) -> (StartOpts, ServeSpawnSpec) {
    let opts = parse_start_opts(args, usage_str);
    let resolved = config::load_resolved(&CliOverrides {
        host: opts.host.clone(),
        port: opts.port,
        models_dir: opts.models_dir.clone(),
        default_model: opts.model.clone(),
        api_key: opts.api_key.clone(),
    })
    .unwrap_or_else(|e| fail(&e));
    let model_query = opts
        .model
        .clone()
        .or(resolved.default_model)
        .unwrap_or_else(|| fail("no model specified (pass <model> or run `rustymetal models use`)"));
    let facts = preflight::probe();
    let model_path = match models::resolve_local_model(&model_query, &resolved.models_dir, &facts) {
        Some(m) => m.path.display().to_string(),
        None if opts.dry_run || Path::new(&model_query).exists() => model_query,
        None => fail(&format!("model '{model_query}' not found in {}", resolved.models_dir.display())),
    };
    let spec = build_serve_spawn_spec(
        &resolved.host,
        resolved.port,
        &model_path,
        opts.alias.as_deref(),
        opts.ctx_size,
        opts.slots.as_deref(),
        &opts.extra_args,
        resolved.api_key,
        opts.allow_unauthenticated_bind,
    )
    .unwrap_or_else(|e| refuse(&e));
    (opts, spec)
}

fn print_dry_run_plan(opts: &StartOpts, spec: &ServeSpawnSpec, dir: &Path) {
    if opts.as_json {
        let doc = Json::Object(vec![
            ("dry_run".into(), Json::Bool(true)),
            ("host".into(), Json::String(spec.host.clone())),
            ("port".into(), Json::from_u64(u64::from(spec.port))),
            ("model".into(), Json::String(spec.model.clone())),
            ("api_key_set".into(), Json::Bool(spec.api_key_set)),
            ("state_dir".into(), Json::String(dir.display().to_string())),
            ("args".into(), Json::Array(spec.args.iter().cloned().map(Json::String).collect())),
        ]);
        println!("{}", doc.to_json());
    } else {
        println!(
            "daemon start (dry-run): http://{}:{} model={} api_key_set={} args={}",
            spec.host, spec.port, spec.model, spec.api_key_set, spec.args.join(" ")
        );
    }
}

fn spawn_prepared(opts: StartOpts, spec: ServeSpawnSpec, dir: &Path) {
    match check_and_clean_state_with(dir, host::pid_rusage, host::proc_name_for_pid) {
        CheckedState::Running { state, .. } => {
            fail(&format!("already running (pid {} on {}:{})", state.pid, state.host, state.port));
        }
        CheckedState::Unverifiable { note, .. } => fail(&note),
        CheckedState::Stopped { stale_note } => {
            if let Some(note) = stale_note { eprintln!("{note}"); }
        }
    }

    let exe = std::env::current_exe().unwrap_or_else(|e| fail(&format!("current_exe: {e}")));
    let mut log_file = open_log_file(dir).unwrap_or_else(|e| fail(&e));
    let log_out = log_file.try_clone().unwrap_or_else(|e| fail(&format!("clone log: {e}")));
    let log_err = log_file.try_clone().unwrap_or_else(|e| fail(&format!("clone log: {e}")));
    let mut cmd = Command::new(&exe);
    cmd.args(&spec.args).stdin(Stdio::null()).stdout(Stdio::from(log_out)).stderr(Stdio::from(log_err));
    if let Some(ref key) = spec.env_api_key {
        cmd.env("RUSTYMETAL_API_KEY", key);
    } else {
        cmd.env_remove("RUSTYMETAL_API_KEY");
    }
    let mut child = cmd.spawn().unwrap_or_else(|e| fail(&format!("spawn {}: {e}", exe.display())));
    let pid = child.id() as i32;
    let ru = host::pid_rusage(pid).unwrap_or_else(|e| {
        let _ = child.kill();
        let _ = child.wait();
        fail(&format!("cannot inspect spawned pid {pid}: {e}"))
    });
    let _ = log_file.write_all(format_startup_log_line(&spec, pid).as_bytes());
    let _ = log_file.sync_data();
    let state = DaemonState {
        pid, start_abstime: ru.start_abstime, host: spec.host, port: spec.port,
        model: spec.model, api_key_set: spec.api_key_set,
    };
    if let Err(e) = write_state(dir, &state) {
        let _ = child.kill();
        let _ = child.wait();
        fail(&e);
    }

    if opts.as_json {
        let mut fields = vec![("started".into(), Json::Bool(true))];
        fields.extend(state_json_fields(&state));
        fields.push(("log".into(), Json::String(dir.join("serve.log").display().to_string())));
        println!("{}", Json::Object(fields).to_json());
    } else {
        println!(
            "daemon: started pid {} on http://{}:{} (log: {})",
            state.pid, state.host, state.port, dir.join("serve.log").display()
        );
    }
}

fn run_start(args: &[String], usage_str: &str) {
    let (opts, spec) = prepare_start(args, usage_str);
    let dir = state_dir();
    if opts.dry_run {
        print_dry_run_plan(&opts, &spec, &dir);
        return;
    }
    spawn_prepared(opts, spec, &dir);
}

fn run_stop(args: &[String]) {
    let (mut timeout_ms, mut as_json, mut i) = (DEFAULT_STOP_TIMEOUT_MS, false, 0);
    while i < args.len() {
        match args[i].as_str() {
            "--timeout-ms" => {
                i += 1;
                timeout_ms = args.get(i).and_then(|v| v.parse::<u64>().ok()).filter(|&n| n >= 50).unwrap_or_else(|| usage(STOP_USAGE));
            }
            "--json" => as_json = true,
            _ => usage(STOP_USAGE),
        }
        i += 1;
    }
    let outcome = stop_daemon_with(
        &state_dir(),
        Duration::from_millis(timeout_ms),
        host::pid_rusage,
        host::proc_name_for_pid,
        host::signal_term_verified,
    )
    .unwrap_or_else(|e| fail(&e));
    match outcome {
        StopOutcome::Stopped { pid, stale_note, .. } => {
            if let Some(n) = stale_note { eprintln!("{n}"); }
            if as_json {
                println!("{}", Json::Object(vec![("stopped".into(), Json::Bool(true)), ("pid".into(), Json::from_u64(pid.max(0) as u64))]).to_json());
            } else {
                println!("daemon: stopped pid {pid}");
            }
        }
        StopOutcome::AlreadyStopped { stale_note } => {
            if let Some(n) = stale_note { eprintln!("{n}"); }
            if as_json {
                println!("{}", Json::Object(vec![("stopped".into(), Json::Bool(false)), ("running".into(), Json::Bool(false))]).to_json());
            } else {
                println!("daemon: not running");
            }
        }
    }
}

fn run_status(args: &[String]) {
    let mut as_json = false;
    for a in args {
        if a == "--json" { as_json = true; } else { usage(STATUS_USAGE); }
    }
    match check_and_clean_state_with(&state_dir(), host::pid_rusage, host::proc_name_for_pid) {
        CheckedState::Running { state, rusage } => {
            if as_json {
                let mut fields = vec![("running".into(), Json::Bool(true))];
                fields.extend(state_json_fields(&state));
                fields.push(("phys_footprint_bytes".into(), Json::from_u64(rusage.phys_footprint)));
                println!("{}", Json::Object(fields).to_json());
            } else {
                println!("daemon: running (pid {}, http://{}:{}, model {}, api_key_set={})", state.pid, state.host, state.port, state.model, state.api_key_set);
            }
        }
        CheckedState::Stopped { stale_note } => {
            if let Some(n) = stale_note { eprintln!("{n}"); }
            if as_json {
                println!("{}", Json::Object(vec![("running".into(), Json::Bool(false))]).to_json());
            } else {
                println!("daemon: stopped");
            }
        }
        CheckedState::Unverifiable { note, .. } => fail(&note),
    }
}

fn run_logs(args: &[String]) {
    let (mut lines, mut i) = (DEFAULT_LOG_LINES, 0);
    while i < args.len() {
        match args[i].as_str() {
            "-n" | "--lines" => {
                i += 1;
                lines = args.get(i).and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or_else(|| usage(LOGS_USAGE));
            }
            _ => usage(LOGS_USAGE),
        }
        i += 1;
    }
    let log_path = state_dir().join("serve.log");
    let text = fs::read_to_string(&log_path).unwrap_or_else(|e| fail(&format!("cannot read {}: {e}", log_path.display())));
    let all: Vec<&str> = text.lines().collect();
    for line in &all[all.len().saturating_sub(lines)..] {
        println!("{line}");
    }
}

pub fn run_up(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") { println!("{START_HELP}"); return; }
    run_start(&args, START_USAGE);
}

pub fn run_down(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") { println!("{STOP_HELP}"); return; }
    run_stop(&args);
}

pub fn run_cli(args: Vec<String>) {
    let Some(first) = args.first().map(String::as_str) else { usage(USAGE) };
    if first == "-h" || first == "--help" { println!("{HELP}"); return; }
    let rest = &args[1..];
    let wants_help = rest.iter().any(|a| a == "-h" || a == "--help");
    match first {
        "start" | "up" => if wants_help { println!("{START_HELP}"); } else { run_start(rest, START_USAGE); }
        "stop" | "down" => if wants_help { println!("{STOP_HELP}"); } else { run_stop(rest); }
        "status" => if wants_help { println!("{STATUS_HELP}"); } else { run_status(rest); }
        "restart" => {
            if wants_help { println!("{RESTART_HELP}"); return; }
            let (opts, spec) = prepare_start(rest, RESTART_USAGE);
            let dir = state_dir();
            if opts.dry_run {
                print_dry_run_plan(&opts, &spec, &dir);
                return;
            }
            match stop_daemon_with(&dir, Duration::from_millis(DEFAULT_STOP_TIMEOUT_MS), host::pid_rusage, host::proc_name_for_pid, host::signal_term_verified) {
                Ok(StopOutcome::Stopped { stale_note, .. } | StopOutcome::AlreadyStopped { stale_note }) => {
                    if let Some(n) = stale_note { eprintln!("{n}"); }
                }
                Err(e) => fail(&e),
            }
            spawn_prepared(opts, spec, &dir);
        }
        "logs" => if wants_help { println!("{LOGS_HELP}"); } else { run_logs(rest); }
        _ => usage(USAGE),
    }
}
