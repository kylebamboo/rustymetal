//! Tune profile admission, model lifecycle, and CLI/config refusal boundaries.

use super::fixture::{
    no_stop_chat, raw_http, slots, spawn_preloaded, tiny_entry_cfg, wait_until,
    write_tiny_safetensors_dir,
};
use crate::tmp_path::TmpPath;
use rustymetal::json::{self, Json};
use rustymetal::preflight::autotune::{ModelByteInventory, ServeProfile, current_tune_profile_key};
use rustymetal::serve::config::{ExplicitServeOverrides, parse_router_config_json};
use rustymetal::serve::{ModelEntryConfig, RouterConfig};
use rustymetal::{Error, T1Thresholds};
use std::fs::{self, File};
use std::path::Path;
use std::process::{Command, ExitStatus};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

fn run_bounded(
    cmd: &mut Command,
    root: &Path,
    name: &str,
    timeout: Duration,
) -> (ExitStatus, String) {
    let log = root.join(name);
    let file = File::create(&log).unwrap();
    let mut child = cmd
        .stdout(file.try_clone().unwrap())
        .stderr(file)
        .spawn()
        .unwrap();
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            break (status, fs::read_to_string(&log).unwrap());
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            child.wait().unwrap();
            panic!(
                "timed out running {cmd:?}: {}",
                fs::read_to_string(&log).unwrap()
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn cli(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
    cmd.current_dir(root)
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_STATE_HOME", root.join("state"))
        .env_remove("RUSTYMETAL_API_KEY");
    cmd
}

#[test]
fn models_config_cli_refuses_tune_flags_before_reading_the_file() {
    let root = TmpPath::dir("router-tune-cli", "root");
    let mut cmd = cli(&root);
    cmd.args([
        "serve",
        "--models-config=missing.json",
        "--no-tune-profile",
        "--profile=team",
        "--kv-dtype=f16",
        "--no-mtp",
        "--pruned-draft-head=off",
        "--no-tune-profile",
        "--host=127.0.0.1",
        "-p=0",
        "--metrics",
        "--memory-budget=16M",
        "--prefill-time-budget-ms=1",
        "--prefetch",
        "--no-mmap",
    ]);
    let (status, log) = run_bounded(&mut cmd, &root, "serve.log", Duration::from_secs(15));
    assert!(!status.success(), "{log}");
    let (_, refusals) = log.split_once("refusing ").expect(&log);
    for (flag, field) in [
        ("--no-tune-profile", "no_tune_profile"),
        ("--profile", "profile"),
        ("--kv-dtype", "kv_dtype"),
        ("--no-mtp", "mtp_draft_k"),
        ("--pruned-draft-head", "pruned_draft_head"),
    ] {
        let raw = format!(r#"{flag} (set "{field}""#);
        let escaped = raw.replace('"', "\\\"");
        assert_eq!(
            refusals.matches(&raw).count() + refusals.matches(&escaped).count(),
            1,
            "{log}"
        );
    }
    for allowed in [
        "--host",
        "-p",
        "--metrics",
        "--memory-budget",
        "--prefill-time-budget-ms",
        "--prefetch",
        "--no-mmap",
    ] {
        assert!(!refusals.contains(&format!("{allowed} (")), "{log}");
    }
    assert!(!log.contains("read --models-config"), "{log}");
}

#[test]
fn serve_and_generate_reject_conflicting_knobs_before_checkpoint_access() {
    let root = TmpPath::dir("tune-cli-conflict", "root");
    for (mode, tail) in [
        ("serve", &["missing.gguf"][..]),
        ("generate", &["missing.gguf", "hi", "1"][..]),
    ] {
        for (flags, diagnostic) in [
            (&["--kv-sinks=1"][..], "--kv-sinks requires --kv-window"),
            (
                &["--kv-quant=none", "--no-kv-tq4-protect-boundaries"][..],
                rustymetal::kvcache::ERR_TQ4_PROTECT_REQUIRES_TQ4,
            ),
            (
                &["--mtp=1", "--draft-model=missing-draft.gguf"][..],
                "--mtp cannot be combined with --draft-model",
            ),
        ] {
            let (status, log) = run_bounded(
                cli(&root).arg(mode).args(flags).args(tail),
                &root,
                "conflict.log",
                Duration::from_secs(15),
            );
            assert_eq!(status.code(), Some(2), "{mode} {flags:?}: {log}");
            assert!(log.contains(diagnostic), "{mode} {flags:?}: {log}");
        }
    }
}

#[test]
fn models_config_validates_inherited_knobs_after_per_model_overrides() {
    for (defaults, fields, diagnostic) in [
        (
            r#""draft_model":"draft.gguf""#,
            r#""mtp_draft_k":1"#,
            "choose one speculative decoder",
        ),
        (
            r#""embeddings":true"#,
            r#""draft_model":"draft.gguf""#,
            "cannot be combined",
        ),
        (r#""kv_sinks":1"#, r#""no_tune_profile":true"#, "requires"),
        (
            r#""coop_prefill_chunk":1"#,
            r#""coop_prefill_chunk":0"#,
            "--coop-prefill-chunk must be >= 1",
        ),
        (
            r#""mtp_draft_p_min":0.5"#,
            r#""mtp_draft_p_min":-0.001"#,
            "--mtp-p-min must be in [0, 1]",
        ),
        (
            r#""mtp_min_accept":1"#,
            r#""mtp_min_accept":1.001"#,
            "--mtp-min-accept must be in [0, 1]",
        ),
        (
            r#""rewind_slots":16"#,
            r#""rewind_slots":17"#,
            "--rewind-slots must be in 0..=16",
        ),
        (
            r#""profile":"team""#,
            r#""profile":"throughput""#,
            "unknown --profile",
        ),
        (
            r#""kv_quant":"q8""#,
            r#""kv_tq4_protect_boundaries":false"#,
            rustymetal::kvcache::ERR_TQ4_PROTECT_REQUIRES_TQ4,
        ),
    ] {
        let config = format!(
            r#"{{"defaults":{{{defaults}}},"models":[{{"path":"fixture.gguf",{fields}}}]}}"#
        );
        let err = parse_router_config_json(&config).unwrap_err();
        assert!(
            matches!(&err, Error::InvalidArgument(msg) if msg.contains(diagnostic)),
            "expected {diagnostic:?} for {fields}, got {err:?}",
        );
    }

    let loaded = parse_router_config_json(r#"{
        "defaults":{"slots":1,"kv_sinks":1,"kv_dtype":"f16","profile":"auto","no_tune_profile":true},
        "models":[
            {"path":"a.gguf","kv_window":32,"no_tune_profile":false},
            {"path":"b.gguf","kv_window":64,"slots":2,"profile":"team"}
        ]
    }"#).unwrap();
    let [a, b] = loaded.models.as_slice() else {
        panic!("expected both models")
    };
    assert_eq!((a.serve.slots, b.serve.slots), (1, 2));
    assert_eq!(
        (a.serve.profile, b.serve.profile),
        (ServeProfile::Auto, ServeProfile::Team)
    );
    assert_eq!(
        (a.serve.kv_config.window, b.serve.kv_config.window),
        (Some(32), Some(64))
    );
    assert_eq!(
        (a.serve.no_tune_profile, b.serve.no_tune_profile),
        (false, true)
    );
    for model in [a, b] {
        for flag in [
            ExplicitServeOverrides::SLOTS,
            ExplicitServeOverrides::KV_QUANT,
            ExplicitServeOverrides::PROFILE,
        ] {
            assert!(
                model.serve.explicit_tune_overrides.contains(flag),
                "{}",
                model.alias
            );
        }
    }
}

const SNAPSHOT_CHILD: &str = "RMX_TEST_TUNE_ADMISSION_CHILD";

#[test]
fn router_pins_tune_snapshot_through_eviction_and_rereads_on_next_load() {
    // The cache path is process-wide. The child isolates it from parallel router tests
    // and runs the in-process server against generated tiny weights.
    if let Some(root) = std::env::var_os(SNAPSHOT_CHILD) {
        check_snapshot_during_eviction(Path::new(&root));
    } else {
        let root = TmpPath::dir("router-tune-snapshot", "root");
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", "tune_admission_boundaries::router_pins_tune_snapshot_through_eviction_and_rereads_on_next_load", "--nocapture"])
            .env(SNAPSHOT_CHILD, root.as_os_str())
            .env("XDG_CACHE_HOME", root.join("cache"));
        let (status, log) = run_bounded(&mut cmd, &root, "snapshot.log", Duration::from_secs(90));
        assert!(status.success(), "{log}");
        assert!(log.contains("1 passed"), "{log}");
        assert!(
            log.contains("t1=custom; serve_knobs: slots=2, profile=team"),
            "{log}"
        );
    }
}

fn check_snapshot_during_eviction(root: &Path) {
    let model = root.join("model");
    write_tiny_safetensors_dir(&model, 0x243F_6A88_85A3_08D3);

    let mut target = ModelEntryConfig::from_serve(
        "target",
        Some(model.clone()),
        tiny_entry_cfg("target", 8, 1).serve,
    );
    target.preload = false;
    target.serve.slots = 1;

    let inventory = ModelByteInventory::from_path(&model).unwrap();
    let cache_dir = root.join("cache/rustymetal");
    fs::create_dir_all(&cache_dir).unwrap();
    let cache = cache_dir.join("tune_profile.json");
    let next = cache_dir.join("replacement.json");
    let key = current_tune_profile_key(&inventory, target.serve.profile);
    let identity = Json::Object(key.json_fields()).to_json();
    let identity = identity.trim_end_matches('}');
    let write_cache = |path: &Path, count, min_m, profile| {
        fs::write(path, format!(
            r#"{{"schema_version":2,"entries":[{identity},"t1_thresholds":{{"t1_gemm_min_m":{min_m}}},"serve_knobs":{{"slots":{count},"profile":"{profile}"}}}}]}}"#
        )).unwrap();
    };
    write_cache(&cache, 2, 12, "team");
    write_cache(&next, 4, T1Thresholds::DEFAULT.t1_gemm_min_m, "batch");

    // Exactly enough budget for the original cache entry. Keep a resident CPU fixture
    // occupying the budget until the admission thread has selected it for eviction.
    let weight_bytes = rustymetal::preflight::estimate_weight_bytes(&model).unwrap();
    assert_eq!(inventory.f16_kv_bytes_per_token, 2 * 2 * 16 * 2 * 2);
    let budget = weight_bytes + 2 * target.serve.ctx_size as u64 * inventory.f16_kv_bytes_per_token;
    let mut victim = tiny_entry_cfg("victim", 8, 1);
    victim.path = Some(model);
    victim.estimated_bytes_override = Some(budget);
    let settings = RouterConfig {
        memory_budget_bytes: Some(budget),
        ..RouterConfig::default()
    };
    let (handle, join) = spawn_preloaded(settings, vec![victim], vec![target]);
    let victim = handle.router().get_handle("victim").unwrap();
    let target = handle.router().get_handle("target").unwrap();
    let addr = handle.local_addr();
    assert_eq!(victim.reserved_bytes(), budget);

    let (entered_tx, entered) = mpsc::sync_channel(1);
    let (release, release_rx) = mpsc::channel();
    let barrier = Mutex::new(Some((entered_tx, release_rx)));
    handle
        .router()
        .set_step_hook(std::sync::Arc::new(move |alias| {
            if alias == "victim"
                && let Some((entered, release)) = barrier.lock().unwrap().take()
            {
                entered.send(()).unwrap();
                let _ = release.recv_timeout(Duration::from_secs(25));
            }
        }));
    let victim_request = std::thread::spawn(move || {
        raw_http(
            addr,
            "POST",
            "/v1/chat/completions",
            &no_stop_chat("victim", "hi", 1),
        )
    });
    entered
        .recv_timeout(Duration::from_secs(15))
        .expect("victim never reached the coordinator barrier");

    let load =
        std::thread::spawn(move || raw_http(addr, "POST", "/models/load", r#"{"model":"target"}"#));
    // Draining is reached only after reading the entry and budgeting the target.
    wait_until("victim to begin eviction", || {
        victim.state().as_str() == "draining"
    });
    assert_eq!(target.reserved_bytes(), 0);
    fs::rename(next, &cache).unwrap();
    release.send(()).unwrap();
    let (status, _, log) = load.join().unwrap();
    assert_eq!(status, 200, "{log}");
    let _ = victim_request.join().unwrap();
    assert_eq!(victim.state().as_str(), "unloaded");
    assert_eq!(slots(&handle, "target").len(), 2);
    let (status, _, body) = raw_http(addr, "GET", "/props?model=target", "");
    assert_eq!(status, 200, "{body}");
    let props = json::parse(&body).unwrap();
    assert_eq!(props.get("profile").and_then(Json::as_str), Some("team"));

    let (status, _, body) = raw_http(addr, "POST", "/models/unload", r#"{"model":"target"}"#);
    assert_eq!(status, 200, "{body}");
    let (status, _, body) = raw_http(addr, "POST", "/models/load", r#"{"model":"target"}"#);
    assert_eq!(status, 507, "{body}");
    assert!(body.contains("insufficient_memory"), "{body}");
    assert_eq!(target.state().as_str(), "unloaded");
    assert_eq!(target.reserved_bytes(), 0);
    assert_eq!(handle.router().memory_used_bytes(), 0);
    handle.shutdown();
    super::fixture::join_router(join);
}
