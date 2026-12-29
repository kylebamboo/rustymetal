#![allow(clippy::unwrap_used, clippy::expect_used)]
//! End-to-end CLI tests for `consumer-dx-s3`:
//! `RUSTYMETAL_API_KEY` env fallback in `serve`, `daemon` (`up`/`down`),
//! `launch` / `disconnect`, and `setup`.

use rustymetal::json::{self, Json};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-s3-cli-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

fn pick_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

fn http_get(port: u16, path: &str, bearer: Option<&str>) -> Option<String> {
    let mut stream = TcpStream::connect_timeout(
        &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
        Duration::from_millis(200),
    )
    .ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n");
    if let Some(tok) = bearer {
        req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).ok()?;
    Some(resp)
}

fn http_get_status(port: u16, path: &str, bearer: Option<&str>) -> Option<u16> {
    http_get(port, path, bearer)?.lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse::<u16>()
        .ok()
}

fn wait_for_http(port: u16, bearer: Option<&str>) -> u16 {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Some(code) = http_get_status(port, "/v1/models", bearer) {
            return code;
        }
        thread::sleep(Duration::from_millis(25));
    }
    panic!("timed out waiting for serve on 127.0.0.1:{port}");
}

#[test]
fn cli_help_and_version_invariants_for_s3_subcommands() {
    let ver = Command::new(bin()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("rustymetal "));

    for args in [
        &["daemon", "--help"][..],
        &["daemon", "start", "--help"][..],
        &["daemon", "stop", "--help"][..],
        &["daemon", "status", "--help"][..],
        &["daemon", "restart", "--help"][..],
        &["daemon", "logs", "--help"][..],
        &["up", "--help"][..],
        &["down", "--help"][..],
        &["launch", "--help"][..],
        &["launch", "list", "--help"][..],
        &["launch", "claude", "--help"][..],
        &["disconnect", "--help"][..],
        &["setup", "--help"][..],
    ] {
        let out = Command::new(bin()).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?} exited {:?}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("usage:"), "{args:?} missing usage: {stdout}");
    }

    let serve_help = Command::new(bin()).args(["serve", "--help"]).output().unwrap();
    assert!(serve_help.status.success());
    let serve_stdout = String::from_utf8_lossy(&serve_help.stdout);
    assert!(serve_stdout.contains("usage:"));
    assert!(
        serve_stdout.contains("RUSTYMETAL_API_KEY"),
        "serve --help missing RUSTYMETAL_API_KEY note"
    );
}

#[test]
fn cli_serve_api_key_env_fallback_and_cli_precedence_e2e() {
    let td = TempDir::new("serve-env");
    let cfg_path = td.0.join("models.json");
    let dummy_path = td.0.join("placeholder.gguf");
    fs::write(&dummy_path, b"not-loaded").unwrap();
    fs::write(
        &cfg_path,
        format!(
            r#"{{"models":[{{"alias":"lazy-demo","path":{},"preload":false}}]}}"#,
            Json::String(dummy_path.display().to_string()).to_json()
        ),
    )
    .unwrap();

    // Case 1: RUSTYMETAL_API_KEY fallback activates auth when --api-key is omitted.
    let port1 = pick_free_port();
    let mut c1 = Command::new(bin())
        .args([
            "serve",
            "--models-config",
            cfg_path.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port1.to_string(),
        ])
        .env("RUSTYMETAL_API_KEY", "env-secret-key")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(wait_for_http(port1, None), 401);
    assert_eq!(http_get_status(port1, "/v1/models", Some("wrong")), Some(401));
    assert_eq!(http_get_status(port1, "/v1/models", Some("env-secret-key")), Some(200));
    let _ = c1.kill();
    let _ = c1.wait();

    // Case 2: CLI --api-key overrides RUSTYMETAL_API_KEY.
    let port2 = pick_free_port();
    let mut c2 = Command::new(bin())
        .args([
            "serve",
            "--models-config",
            cfg_path.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port2.to_string(),
            "--api-key",
            "cli-secret-key",
        ])
        .env("RUSTYMETAL_API_KEY", "env-secret-key")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(wait_for_http(port2, Some("env-secret-key")), 401);
    assert_eq!(http_get_status(port2, "/v1/models", Some("cli-secret-key")), Some(200));
    let _ = c2.kill();
    let _ = c2.wait();

    // Case 3: Empty RUSTYMETAL_API_KEY="" is ignored (no auth required).
    let port3 = pick_free_port();
    let mut c3 = Command::new(bin())
        .args([
            "serve",
            "--models-config",
            cfg_path.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port3.to_string(),
        ])
        .env("RUSTYMETAL_API_KEY", "")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(wait_for_http(port3, None), 200);
    let _ = c3.kill();
    let _ = c3.wait();
}

#[test]
fn cli_daemon_dry_run_non_loopback_refusal_and_stale_pid_never_signals() {
    let td = TempDir::new("daemon");
    let xdg_cfg = td.0.join("xdg-cfg");
    let xdg_state = td.0.join("xdg-state");
    let models = td.0.join("models");
    fs::create_dir_all(&models).unwrap();

    // 1. Dry-run with secret key: --metrics present, api_key_set true, zero argv/stdout secret leak
    let secret = "sk-daemon-env-only-9876";
    let dry = Command::new(bin())
        .args(["daemon", "start", "qwen3-8b", "--dry-run", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env("RUSTYMETAL_API_KEY", secret)
        .output()
        .unwrap();
    assert!(dry.status.success(), "stderr: {}", String::from_utf8_lossy(&dry.stderr));
    let stdout = String::from_utf8_lossy(&dry.stdout);
    assert!(!stdout.contains(secret), "secret leaked in dry-run output: {stdout}");
    let doc = json::parse(&stdout).unwrap();
    assert_eq!(doc.get("api_key_set").and_then(Json::as_bool), Some(true));
    let args = doc.get("args").and_then(Json::as_array).unwrap();
    assert!(args.iter().any(|v| v.as_str() == Some("--metrics")));
    assert!(!args.iter().any(|v| v.as_str().is_some_and(|s| s.contains("api-key"))));

    // 2. Non-loopback bind without api_key refused with exit 2 and verbatim string
    let refused = Command::new(bin())
        .args([
            "daemon",
            "start",
            "qwen3-8b",
            "--host",
            "0.0.0.0",
            "--dry-run",
            "--models-dir",
        ])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env_remove("RUSTYMETAL_API_KEY")
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&refused.stderr).trim(),
        "daemon: REFUSED: non-loopback bind '0.0.0.0' without api_key (pass --allow-unauthenticated-bind to override)"
    );

    // Explicit --allow-unauthenticated-bind succeeds
    let allowed = Command::new(bin())
        .args([
            "daemon",
            "start",
            "qwen3-8b",
            "--host",
            "0.0.0.0",
            "--allow-unauthenticated-bind",
            "--dry-run",
            "--models-dir",
        ])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env_remove("RUSTYMETAL_API_KEY")
        .output()
        .unwrap();
    assert!(allowed.status.success());

    // 3. Stale PID pointing at a live /bin/sleep child with wrong start_abstime:
    //    `daemon stop` MUST clear state, emit exact note, and NEVER signal the child!
    let mut sleeper = Command::new("/bin/sleep").arg("30").spawn().unwrap();
    let sleep_pid = sleeper.id();
    let state_dir = xdg_state.join("rustymetal");
    fs::create_dir_all(&state_dir).unwrap();
    fs::write(state_dir.join("serve.pid"), format!("{sleep_pid}\n")).unwrap();
    fs::write(
        state_dir.join("serve.json"),
        format!(
            "{{\"pid\":{sleep_pid},\"start_abstime\":1,\"host\":\"127.0.0.1\",\"port\":8080,\"model\":\"x\",\"api_key_set\":false}}\n"
        ),
    )
    .unwrap();

    let stop_out = Command::new(bin())
        .args(["daemon", "stop", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(stop_out.status.success(), "stderr: {}", String::from_utf8_lossy(&stop_out.stderr));
    assert_eq!(
        String::from_utf8_lossy(&stop_out.stderr).trim(),
        format!("daemon: note: stale serve.pid ({sleep_pid}) start_abstime mismatch; cleared state")
    );
    assert!(!state_dir.join("serve.pid").exists());
    assert!(!state_dir.join("serve.json").exists());
    // Sleeper MUST still be alive!
    assert!(sleeper.try_wait().unwrap().is_none(), "stale PID was erroneously signaled!");
    let _ = sleeper.kill();
    let _ = sleeper.wait();
}

#[test]
fn cli_daemon_restart_dry_run_and_invalid_opts_preserve_running_daemon() {
    let td = TempDir::new("restart-guard");
    let xdg_cfg = td.0.join("xdg-cfg");
    let xdg_state = td.0.join("xdg-state");
    let models = td.0.join("models");
    fs::create_dir_all(&models).unwrap();

    // Spawn a real live `rustymetal serve` router (preload=false, zero GPU) and record its real identity.
    let cfg_path = td.0.join("models.json");
    let dummy_path = td.0.join("placeholder.gguf");
    fs::write(&dummy_path, b"not-loaded").unwrap();
    fs::write(
        &cfg_path,
        format!(
            r#"{{"models":[{{"alias":"lazy-demo","path":{},"preload":false}}]}}"#,
            Json::String(dummy_path.display().to_string()).to_json()
        ),
    )
    .unwrap();

    let port = pick_free_port();
    let mut live = Command::new(bin())
        .args([
            "serve",
            "--models-config",
            cfg_path.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    assert_eq!(wait_for_http(port, None), 200);

    let pid = live.id() as i32;
    let ru = kernels::metal::host::pid_rusage(pid).unwrap();
    let state_dir = xdg_state.join("rustymetal");
    fs::create_dir_all(&state_dir).unwrap();
    let pid_file = state_dir.join("serve.pid");
    let json_file = state_dir.join("serve.json");
    let saved_json = format!(
        "{{\"pid\":{pid},\"start_abstime\":{},\"host\":\"127.0.0.1\",\"port\":{port},\"model\":\"lazy-demo\",\"api_key_set\":false}}\n",
        ru.start_abstime
    );
    fs::write(&pid_file, format!("{pid}\n")).unwrap();
    fs::write(&json_file, &saved_json).unwrap();

    // 1. `daemon restart --dry-run` must succeed and leave the live daemon & state untouched.
    let dry = Command::new(bin())
        .args(["daemon", "restart", "qwen3-8b", "--dry-run", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(dry.status.success(), "stderr: {}", String::from_utf8_lossy(&dry.stderr));
    assert!(live.try_wait().unwrap().is_none(), "restart --dry-run stopped live daemon!");
    assert_eq!(http_get_status(port, "/v1/models", None), Some(200));
    assert_eq!(fs::read_to_string(&pid_file).unwrap().trim(), pid.to_string());
    assert_eq!(fs::read_to_string(&json_file).unwrap(), saved_json);

    // 2. Invalid flag -> exit 2, live daemon & state untouched.
    let bad_flag = Command::new(bin())
        .args(["daemon", "restart", "--no-such-flag"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert_eq!(bad_flag.status.code(), Some(2));
    assert!(live.try_wait().unwrap().is_none(), "invalid flag stopped live daemon!");
    assert!(pid_file.exists() && json_file.exists());

    // 3. Non-loopback refusal -> exit 2, live daemon & state untouched.
    let refused = Command::new(bin())
        .args([
            "daemon",
            "restart",
            dummy_path.to_str().unwrap(),
            "--host",
            "0.0.0.0",
            "--models-dir",
        ])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env_remove("RUSTYMETAL_API_KEY")
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&refused.stderr).trim(),
        "daemon: REFUSED: non-loopback bind '0.0.0.0' without api_key (pass --allow-unauthenticated-bind to override)"
    );
    assert!(live.try_wait().unwrap().is_none(), "non-loopback refusal stopped live daemon!");
    assert!(pid_file.exists() && json_file.exists());

    // 4. Missing model -> exit 1, live daemon & state untouched.
    let missing = Command::new(bin())
        .args(["daemon", "restart", "definitely-missing-model", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(1));
    assert!(live.try_wait().unwrap().is_none(), "missing model stopped live daemon!");
    assert!(pid_file.exists() && json_file.exists());

    // 5. Passthrough --host after '--' -> exit 2, live daemon & state untouched.
    let passthrough = Command::new(bin())
        .args(["daemon", "restart", "qwen3-8b", "--dry-run", "--models-dir"])
        .arg(&models)
        .args(["--", "--host", "0.0.0.0"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert_eq!(passthrough.status.code(), Some(2));
    assert!(live.try_wait().unwrap().is_none(), "passthrough refusal stopped live daemon!");
    assert!(pid_file.exists() && json_file.exists());

    // 6. Cleanly verify live daemon status and stop via verified SIGTERM.
    let st = Command::new(bin())
        .args(["daemon", "status", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(st.status.success());
    let st_doc = json::parse(&String::from_utf8_lossy(&st.stdout)).unwrap();
    assert_eq!(st_doc.get("running").and_then(Json::as_bool), Some(true));
    assert_eq!(st_doc.get("pid").and_then(Json::as_u64), Some(pid as u64));

    // Reap the child as soon as `daemon stop` delivers verified SIGTERM (matching PID 1 reaping a real daemon).
    let reaper = thread::spawn(move || live.wait().unwrap());
    let stop = Command::new(bin())
        .args(["daemon", "stop", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(stop.status.success(), "stderr: {}", String::from_utf8_lossy(&stop.stderr));
    let _ = reaper.join().unwrap();
    assert!(!pid_file.exists() && !json_file.exists());
}

#[test]
fn cli_launch_env_config_backups_and_disconnect_drift_flow() {
    let td = TempDir::new("launch");
    let xdg_cfg = td.0.join("xdg-cfg");
    let xdg_state = td.0.join("xdg-state");

    // 1. launch list is strictly read-only
    let list = Command::new(bin())
        .args(["launch", "list", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(list.status.success());
    assert!(!xdg_cfg.exists() && !xdg_state.exists());
    let list_json = json::parse(&String::from_utf8_lossy(&list.stdout)).unwrap();
    assert_eq!(list_json.get("tools").and_then(Json::as_array).map(<[Json]>::len), Some(6));

    // 2. launch claude --dry-run --json: no /v1, empty ANTHROPIC_API_KEY, NO_PROXY/no_proxy union, masked secret
    let secret = "sk-claude-secret-key";
    let claude = Command::new(bin())
        .args(["launch", "claude", "--model", "qwen3-8b", "--port", "8090", "--dry-run", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env("RUSTYMETAL_API_KEY", secret)
        .env("NO_PROXY", "corp.example,LOCALHOST")
        .env("no_proxy", "10.0.0.1,127.0.0.1")
        .output()
        .unwrap();
    assert!(claude.status.success(), "stderr: {}", String::from_utf8_lossy(&claude.stderr));
    let claude_out = String::from_utf8_lossy(&claude.stdout);
    assert!(!claude_out.contains(secret));
    let cdoc = json::parse(&claude_out).unwrap();
    let cenv = cdoc.get("env").unwrap();
    assert_eq!(cenv.get("ANTHROPIC_BASE_URL").and_then(Json::as_str), Some("http://127.0.0.1:8090"));
    assert_eq!(cenv.get("ANTHROPIC_API_KEY").and_then(Json::as_str), Some(""));
    assert_eq!(cenv.get("ANTHROPIC_AUTH_TOKEN").and_then(Json::as_str), Some("***"));
    assert_eq!(cenv.get("ANTHROPIC_MODEL").and_then(Json::as_str), Some("qwen3-8b"));
    assert_eq!(
        cenv.get("NO_PROXY").and_then(Json::as_str),
        Some("corp.example,LOCALHOST,10.0.0.1,127.0.0.1,::1")
    );
    assert_eq!(
        cenv.get("no_proxy").and_then(Json::as_str),
        Some("corp.example,LOCALHOST,10.0.0.1,127.0.0.1,::1")
    );

    // 3. launch aider --dry-run --json: /v1 and --model openai/<alias>
    let aider = Command::new(bin())
        .args(["launch", "aider", "--model", "qwen3-8b", "--port", "8090", "--dry-run", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .env_remove("RUSTYMETAL_API_KEY")
        .env_remove("NO_PROXY")
        .env_remove("no_proxy")
        .output()
        .unwrap();
    assert!(aider.status.success());
    let adoc = json::parse(&String::from_utf8_lossy(&aider.stdout)).unwrap();
    assert_eq!(
        adoc.get("env").and_then(|e| e.get("OPENAI_API_BASE")).and_then(Json::as_str),
        Some("http://127.0.0.1:8090/v1")
    );
    let aargs = adoc.get("args").and_then(Json::as_array).unwrap();
    assert_eq!(aargs[0].as_str(), Some("--model"));
    assert_eq!(aargs[1].as_str(), Some("openai/qwen3-8b"));

    // 4. Config-backed opencode: missing config dir fails closed (exit 1), --dry-run succeeds with zero writes
    let oc_dir = xdg_cfg.join("opencode");
    let miss = Command::new(bin())
        .args(["launch", "opencode", "--model", "qwen3-8b"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert_eq!(miss.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&miss.stderr).trim(),
        format!("launch opencode: config dir {} not found; pass --dry-run to preview", oc_dir.display())
    );

    let dry_oc = Command::new(bin())
        .args(["launch", "opencode", "--model", "qwen3-8b", "--dry-run", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(dry_oc.status.success());
    assert!(!oc_dir.exists() && !xdg_state.exists());

    // 5. Create opencode config dir + original file -> launch twice -> verify .orig.json preserved + perms 0700/0600
    fs::create_dir_all(&oc_dir).unwrap();
    let oc_file = oc_dir.join("opencode.json");
    let orig_body = "{\"custom\":true}\n";
    fs::write(&oc_file, orig_body).unwrap();
    fs::set_permissions(&oc_file, fs::Permissions::from_mode(0o640)).unwrap();

    let l1 = Command::new(bin())
        .args(["launch", "opencode", "--model", "qwen3-8b", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(l1.status.success(), "stderr: {}", String::from_utf8_lossy(&l1.stderr));
    let bdir = xdg_state.join("rustymetal").join("backups");
    assert_eq!(fs::metadata(&bdir).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(fs::metadata(bdir.join("manifest.json")).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(fs::metadata(bdir.join("opencode.orig.json")).unwrap().permissions().mode() & 0o777, 0o600);
    let mdoc = json::parse(&fs::read_to_string(bdir.join("manifest.json")).unwrap()).unwrap();
    let entry0 = &mdoc.get("entries").and_then(Json::as_array).unwrap()[0];
    for key in ["tool", "target_path", "backup_file", "orig_sha256", "patched_sha256", "existed", "mode"] {
        assert!(entry0.get(key).is_some(), "manifest.json missing required key {key}");
    }
    assert_eq!(entry0.get("tool").and_then(Json::as_str), Some("opencode"));
    assert_eq!(entry0.get("existed").and_then(Json::as_bool), Some(true));
    assert_eq!(entry0.get("mode").and_then(Json::as_u64), Some(0o640));

    let l2 = Command::new(bin())
        .args(["launch", "opencode", "--model", "gemma4-e4b", "--port", "9090", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(l2.status.success());
    let l2_json = json::parse(&String::from_utf8_lossy(&l2.stdout)).unwrap();
    assert_eq!(l2_json.get("preserved_existing_backup").and_then(Json::as_bool), Some(true));
    assert_eq!(fs::read_to_string(bdir.join("opencode.orig.json")).unwrap(), orig_body);

    // 6. Modify target externally -> disconnect refuses without --force (exit 1), succeeds with --force
    fs::write(&oc_file, "{\"custom\":\"drifted\"}\n").unwrap();
    let disc_refused = Command::new(bin())
        .args(["disconnect", "opencode"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert_eq!(disc_refused.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&disc_refused.stderr).trim(),
        format!("disconnect: REFUSED: '{}' modified since launch (pass --force to overwrite)", oc_file.display())
    );

    let disc_force = Command::new(bin())
        .args(["disconnect", "opencode", "--force", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(disc_force.status.success(), "stderr: {}", String::from_utf8_lossy(&disc_force.stderr));
    assert_eq!(fs::read_to_string(&oc_file).unwrap(), orig_body);
    assert_eq!(fs::metadata(&oc_file).unwrap().permissions().mode() & 0o777, 0o640);

    // 7. existed == false cleanup: cline config dir exists, settings.json created by launch, deleted by disconnect
    let cline_dir = xdg_cfg.join("cline");
    fs::create_dir_all(&cline_dir).unwrap();
    let cline_file = cline_dir.join("settings.json");
    assert!(!cline_file.exists());
    let lc = Command::new(bin())
        .args(["launch", "cline", "--model", "qwen3-8b", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(lc.status.success());
    assert!(cline_file.exists());
    let dc = Command::new(bin())
        .args(["disconnect", "cline", "--json"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .env("XDG_STATE_HOME", &xdg_state)
        .output()
        .unwrap();
    assert!(dc.status.success());
    assert!(!cline_file.exists());
}

#[test]
fn cli_setup_dry_run_non_tty_refusal_and_yes_apply() {
    let td = TempDir::new("setup");
    let xdg_cfg = td.0.join("xdg-cfg");
    let models = td.0.join("models");

    // 1. --dry-run --json writes nothing and returns live host RAM tier + catalog presets
    let dry = Command::new(bin())
        .args(["setup", "--dry-run", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .output()
        .unwrap();
    assert!(dry.status.success(), "stderr: {}", String::from_utf8_lossy(&dry.stderr));
    assert!(!xdg_cfg.exists() && !models.exists());
    let dry_json = json::parse(&String::from_utf8_lossy(&dry.stdout)).unwrap();
    assert_eq!(dry_json.get("dry_run").and_then(Json::as_bool), Some(true));
    assert_eq!(dry_json.get("applied").and_then(Json::as_bool), Some(false));
    assert!(dry_json.get("ram_gb").and_then(Json::as_u64).unwrap_or(0) > 0);
    assert!(
        dry_json
            .get("recommended_presets")
            .and_then(Json::as_array)
            .is_some_and(|a| !a.is_empty())
    );

    // 2. Non-TTY stdin without --yes or --dry-run refuses cleanly with exit 2 (never hangs)
    let non_tty = Command::new(bin())
        .args(["setup", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(non_tty.status.code(), Some(2));
    assert!(!xdg_cfg.exists());

    // 3. --yes --json applies config atomically (0600) and creates models_dir
    let yes = Command::new(bin())
        .args(["setup", "--yes", "--json", "--model", "qwen3-8b", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .output()
        .unwrap();
    assert!(yes.status.success(), "stderr: {}", String::from_utf8_lossy(&yes.stderr));
    let yes_json = json::parse(&String::from_utf8_lossy(&yes.stdout)).unwrap();
    assert_eq!(yes_json.get("applied").and_then(Json::as_bool), Some(true));
    assert_eq!(
        yes_json.get("selected_preset").and_then(|s| s.get("id")).and_then(Json::as_str),
        Some("qwen3-8b")
    );
    assert!(models.is_dir());
    let cfg_file = xdg_cfg.join("rustymetal").join("config.json");
    assert_eq!(fs::metadata(&cfg_file).unwrap().permissions().mode() & 0o777, 0o600);
    let saved = json::parse(&fs::read_to_string(&cfg_file).unwrap()).unwrap();
    assert_eq!(saved.get("default_model").and_then(Json::as_str), Some("qwen3-8b"));
}

#[test]
fn cli_tune_generate_and_daemon_traps_fail_closed_with_exit_2() {
    let td = TempDir::new("cli-traps");
    let xdg_cfg = td.0.join("xdg-cfg");
    let models = td.0.join("models");
    fs::create_dir_all(&models).unwrap();

    // 1. `tune --exact` / `--t2` / `--cpu` exit 2 with verbatim refusal (not silent exit 0).
    let want_tune_err = "tune: cannot tune under --exact, --t2, or --cpu (Tier T2 schedule is fixed)";
    for flag in ["--exact", "--t2", "--cpu"] {
        let out = Command::new(bin())
            .args(["tune", flag])
            .env("XDG_CONFIG_HOME", &xdg_cfg)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "tune {flag} must exit 2");
        assert!(String::from_utf8_lossy(&out.stderr).contains(want_tune_err), "tune {flag}");
    }

    // 2. `tune --no-tune-profile` emits provenance note and proceeds (does NOT silently exit 0).
    let no_prof = Command::new(bin())
        .args(["tune", "--no-tune-profile", "--dry-run", "--models-dir"])
        .arg(&models)
        .args(["--model", "/nonexistent-tune-model.gguf"])
        .env("XDG_CONFIG_HOME", &xdg_cfg)
        .output()
        .unwrap();
    assert_eq!(no_prof.status.code(), Some(1), "must proceed to model resolution, not exit 0");
    let no_prof_err = String::from_utf8_lossy(&no_prof.stderr);
    assert!(no_prof_err.contains("tune: ignoring existing tune_profile.json; seeding from static T1 defaults"));
    assert!(no_prof_err.contains("not found"));

    // 3. `generate` unknown single-dash flag and duplicate model exit 2 before any model load.
    let gen_unk = Command::new(bin()).args(["generate", "-z", "/tmp/m", "hi"]).output().unwrap();
    assert_eq!(gen_unk.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&gen_unk.stderr).contains("unknown flag -z"));
    let gen_dup = Command::new(bin()).args(["generate", "-m", "/tmp/a", "/tmp/b", "hi"]).output().unwrap();
    assert_eq!(gen_dup.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&gen_dup.stderr).contains("duplicate model"));

    // 4. `daemon start -- <managed>` refuses with exit 2 before spawning.
    for (extra, want) in [
        (&["--alias", "foo"][..], "daemon: REFUSED: pass '--alias' before '--' so bind policy and state stay enforced"),
        (&["-c=4096"][..], "daemon: REFUSED: pass '-c=4096' before '--' so bind policy and state stay enforced"),
        (&["--parallel", "2"][..], "daemon: REFUSED: pass '--parallel' before '--' so bind policy and state stay enforced"),
        (&["-m", "/tmp/other.gguf"][..], "daemon: REFUSED: pass '-m' before '--' so bind policy and state stay enforced"),
        (&["--models-config=/tmp/m.json"][..], "daemon: REFUSED: --models-config is not supported in single-model daemon mode"),
    ] {
        let mut cmd = Command::new(bin());
        cmd.args(["daemon", "start", "qwen3-8b", "--dry-run", "--models-dir"])
            .arg(&models)
            .arg("--")
            .args(extra)
            .env("XDG_CONFIG_HOME", &xdg_cfg);
        let out = cmd.output().unwrap();
        assert_eq!(out.status.code(), Some(2), "daemon extra {extra:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(want), "daemon extra {extra:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn sealed_auto_props_reports_resolved_mode_for_cli_and_models_json() {
    let td = TempDir::new("sealed-auto");
    let model = td.0.join("tiny");
    crate::write_tiny_model(&model);
    let config = td.0.join("models.json");
    fs::write(&config, format!(
        r#"{{"models":[{{"alias":"tiny","path":{},"preload":true,"kv_quant":"auto","ctx_size":128,"slots":1,"cpu":true,"no_tune_profile":true}}]}}"#,
        Json::String(model.display().to_string()).to_json()
    )).unwrap();
    let model = model.to_str().unwrap();
    let router_model = format!("tiny={model}");
    let shared = ["--kv-quant", "auto", "--ctx-size", "128", "--cpu", "--no-tune-profile"];
    for (path, opts, slots) in [
        ("/props", [vec!["-m", model], shared.to_vec()].concat(), 1),
        ("/props", [vec!["-m", model, "--slots", "3"], shared.to_vec()].concat(), 3),
        ("/props?model=tiny", [vec!["-m", router_model.as_str()], shared.to_vec()].concat(), 2),
        ("/props?model=tiny", vec!["--models-config", config.to_str().unwrap()], 1),
    ] {
        let port = pick_free_port();
        let mut child = Command::new(bin()).args(["serve", "--port", &port.to_string()])
            .args(opts).env_remove("RUSTYMETAL_API_KEY").stderr(Stdio::piped()).spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let response = loop {
            if let Some(response) = http_get(port, path, None)
                && response.lines().next().is_some_and(|s| s.contains(" 200 "))
            {
                break Some(response);
            }
            if Instant::now() >= deadline || child.try_wait().unwrap().is_some() { break None; }
            thread::sleep(Duration::from_millis(25));
        };
        let _ = child.kill();
        let output = child.wait_with_output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        let response = response.unwrap_or_else(|| panic!("{path}: {stderr}"));
        let body = response.split_once("\r\n\r\n").unwrap().1;
        let props = json::parse(body).unwrap();
        assert_eq!(props.get("kv_quant").and_then(Json::as_str), Some("none"));
        assert_eq!(props.get("total_slots").and_then(Json::as_u64), Some(slots));
        let expected = format!("serve: --kv-quant auto resolved to none (ctx=128, slots={slots}, kv_est=");
        assert_eq!(stderr.matches(&expected).count(), 1, "{stderr}");
    }
}
