//! Unit tests for `consumer-dx-s1` CLI modules (`config`, `catalog`, `curl`, `doctor`, `models`).

use super::{catalog, config, curl, doctor, models};
use rustymetal::json::{self, Json};
use rustymetal::preflight;
use rustymetal::sha256::{STREAM_CHUNK_BYTES, sha256_hex};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const GIB: u64 = 1 << 30;
static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-s1-unit-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        if let Err(e) = fs::create_dir_all(&p) {
            panic!("create temp dir: {e}");
        }
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn config_precedence_cli_over_env_over_file_over_defaults() {
    let defaults = config::resolve_with(
        None,
        &config::EnvOverrides {
            home: Some("/mock-home/demo".into()),
            ..config::EnvOverrides::default()
        },
        &config::CliOverrides::default(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(defaults.host, "127.0.0.1");
    assert_eq!(defaults.port, 8080);
    assert_eq!(defaults.models_dir, PathBuf::from("/mock-home/demo/models"));
    assert_eq!(defaults.default_model, None);
    assert_eq!(defaults.api_key, None);

    let file = config::ConfigFile {
        host: Some("127.0.0.2".into()),
        port: Some(9090),
        models_dir: Some("/data/file-models".into()),
        default_model: Some("file-model.gguf".into()),
        api_key: Some("file-secret".into()),
    };
    let from_file = config::resolve_with(
        Some(&file),
        &config::EnvOverrides::default(),
        &config::CliOverrides::default(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(from_file.host, "127.0.0.2");
    assert_eq!(from_file.port, 9090);
    assert_eq!(from_file.models_dir, PathBuf::from("/data/file-models"));
    assert_eq!(from_file.default_model.as_deref(), Some("file-model.gguf"));
    assert_eq!(from_file.api_key.as_deref(), Some("file-secret"));

    let env = config::EnvOverrides {
        host: Some("127.0.0.3".into()),
        port: Some("7777".into()),
        models_dir: Some("/data/env-models".into()),
        default_model: Some("env-model.gguf".into()),
        api_key: Some("env-secret".into()),
        home: Some("/mock-home/demo".into()),
    };
    let from_env = config::resolve_with(Some(&file), &env, &config::CliOverrides::default())
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(from_env.host, "127.0.0.3");
    assert_eq!(from_env.port, 7777);
    assert_eq!(from_env.models_dir, PathBuf::from("/data/env-models"));
    assert_eq!(from_env.default_model.as_deref(), Some("env-model.gguf"));
    assert_eq!(from_env.api_key.as_deref(), Some("env-secret"));

    let cli = config::CliOverrides {
        host: Some("127.0.0.4".into()),
        port: Some(6060),
        models_dir: Some("/data/cli-models".into()),
        default_model: Some("cli-model.gguf".into()),
        api_key: Some("cli-secret".into()),
    };
    let from_cli = config::resolve_with(Some(&file), &env, &cli).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(from_cli.host, "127.0.0.4");
    assert_eq!(from_cli.port, 6060);
    assert_eq!(from_cli.models_dir, PathBuf::from("/data/cli-models"));
    assert_eq!(from_cli.default_model.as_deref(), Some("cli-model.gguf"));
    assert_eq!(from_cli.api_key.as_deref(), Some("cli-secret"));
}

#[test]
fn rejects_unknown_key() {
    let p = Path::new("/tmp/test-rustymetal/config.json");
    let err = config::parse_config_str(r#"{"schema_version": 1, "bogus_opt": true}"#, p)
        .err()
        .unwrap_or_else(|| panic!("expected unknown key error"));
    assert_eq!(err, format!("config: unknown key \"bogus_opt\" in {}", p.display()));
    assert!(config::parse_config_str(r#"{"host": "127.0.0.1"}"#, p).is_err());
    assert!(config::parse_config_str(r#"{"schema_version": 2}"#, p).is_err());
}

#[test]
fn config_atomic_write_0600_and_api_key_masking() {
    let td = TempDir::new("atomic");
    let cfg_dir = td.0.join("xdg").join("rustymetal");
    let cfg_path = cfg_dir.join("config.json");
    let secret = "sk-do-not-leak-99887766";
    let cfg = config::ConfigFile {
        host: Some("127.0.0.1".into()),
        port: Some(8123),
        models_dir: Some("/tmp/models".into()),
        default_model: Some("qwen3-8b".into()),
        api_key: Some(secret.into()),
    };
    config::save_config_to(&cfg_path, &cfg).unwrap_or_else(|e| panic!("save: {e}"));

    let dir_mode = fs::metadata(&cfg_dir)
        .unwrap_or_else(|e| panic!("dir meta: {e}"))
        .permissions()
        .mode()
        & 0o777;
    let file_mode = fs::metadata(&cfg_path)
        .unwrap_or_else(|e| panic!("file meta: {e}"))
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(dir_mode, 0o700);
    assert_eq!(file_mode, 0o600);
    assert!(!cfg_dir.join(format!(".config.json.tmp.{}", std::process::id())).exists());

    let loaded = config::load_config_from(&cfg_path)
        .unwrap_or_else(|e| panic!("reload: {e}"))
        .unwrap_or_else(|| panic!("expected Some(ConfigFile)"));
    assert_eq!(loaded, cfg);

    let resolved = config::resolve_with(
        Some(&loaded),
        &config::EnvOverrides::default(),
        &config::CliOverrides::default(),
    )
    .unwrap_or_else(|e| panic!("{e}"));
    let text = config::render_resolved_text(&resolved, &cfg_path);
    assert!(!text.contains(secret), "plaintext api_key leaked in text output");
    assert!(text.contains("api_key:       ***"));
    let js = config::render_resolved_json(&resolved, &cfg_path);
    assert!(!js.contains(secret), "plaintext api_key leaked in json output");
    let parsed = json::parse(&js).unwrap_or_else(|e| panic!("invalid json: {e}"));
    assert_eq!(parsed.get("api_key").and_then(Json::as_str), Some("***"));
    assert_eq!(parsed.get("api_key_set").and_then(Json::as_bool), Some(true));

    assert_eq!(
        config::config_path_from(Some(Path::new("/xdg")), Some(Path::new("/mock-home/u"))),
        PathBuf::from("/xdg/rustymetal/config.json")
    );
    assert_eq!(
        config::config_path_from(None, Some(Path::new("/mock-home/u"))),
        PathBuf::from("/mock-home/u/.config/rustymetal/config.json")
    );
}

#[test]
fn catalog_entries_pass_curl_allowlist_and_ram_tiers() {
    let mut ids = HashSet::new();
    let mut files = HashSet::new();
    for e in catalog::all() {
        assert!(ids.insert(e.id), "duplicate catalog id {}", e.id);
        assert!(files.insert(e.filename), "duplicate filename {}", e.filename);
        assert!(curl::validate_https_url(e.url, curl::DOWNLOAD_ALLOWLIST).is_ok());
        assert!(curl::validate_safe_filename(e.filename).is_ok());
    }
    assert_eq!(catalog::find("QWEN3-8B").map(|e| e.id), Some("qwen3-8b"));
    assert_eq!(catalog::ram_tier_label(16), "8-18 GB");
    assert_eq!(catalog::ram_tier_label(128), "96-128+ GB");
    assert!(catalog::recommended_for_ram_gb(128).iter().any(|e| e.id == "qwen4-95b-a6b"));
}

#[test]
fn curl_allowlist_rejects_bad_hosts_at_sign_and_ip_literals() {
    for ok_host in curl::DOWNLOAD_ALLOWLIST {
        let u = format!("https://{ok_host}/org/repo/resolve/main/model.gguf");
        let v = curl::validate_https_url(&u, curl::DOWNLOAD_ALLOWLIST)
            .unwrap_or_else(|e| panic!("expected ok for {u}: {e}"));
        assert_eq!(v.host, *ok_host);
    }
    let bad_cases = [
        ("https://evil.example/model.gguf", "evil.example"),
        ("http://huggingface.co/model.gguf", "huggingface.co"),
        ("https://huggingface.co@evil.example/model.gguf", "huggingface.co@evil.example"),
        ("https://127.0.0.1/model.gguf", "127.0.0.1"),
        ("https://[::1]/model.gguf", "[::1]"),
        ("https://2130706433/model.gguf", "2130706433"),
        ("https://huggingface.co\\@evil.example/m.gguf", "huggingface.co\\@evil.example"),
        ("https://rustymetal.org/model.gguf", "rustymetal.org"),
        ("https://huggingface.co:8443/model.gguf", "huggingface.co:8443"),
    ];
    for (url, expected_host) in bad_cases {
        let err = curl::validate_https_url(url, curl::DOWNLOAD_ALLOWLIST)
            .err()
            .unwrap_or_else(|| panic!("expected refusal for {url}"));
        assert_eq!(err.exit_code(), 2, "url={url}");
        assert_eq!(
            err.message(),
            format!("models pull: REFUSED: host '{expected_host}' is not in the HTTPS allowlist"),
            "url={url}"
        );
    }
}

#[test]
fn curl_redirect_hop_limit_and_hf_token_host_scoping() {
    let hops = [
        "https://hf.co/r/resolve/main/m.gguf",
        "https://huggingface.co/r/resolve/main/m.gguf",
        "https://cdn-lfs.huggingface.co/blob/1",
        "https://cdn-lfs-us-1.huggingface.co/blob/2",
        "https://cdn-lfs-eu-1.huggingface.co/blob/3",
        "https://cas-bridge.xethub.hf.co/blob/final",
    ];
    let mut seen_auth: Vec<(String, bool)> = Vec::new();
    let mut idx = 0usize;
    let res = curl::resolve_redirects_with(hops[0], curl::DOWNLOAD_ALLOWLIST, |url, host| {
        let cfg = curl::build_auth_stdin_config(host, Some("hf_valid_token_123"))?;
        let args = curl::head_probe_args(url, cfg.is_some());
        assert_eq!(args.first().map(String::as_str), Some("-q"));
        assert!(!args.iter().any(|a| a == "--location" || a == "--location-trusted" || a == "-L"));
        assert!(!args.iter().any(|a| a.contains("hf_valid_token_123")));
        seen_auth.push((host.to_string(), cfg.is_some()));
        idx += 1;
        if idx < hops.len() {
            Ok(curl::ProbeResponse {
                status_code: 302,
                redirect_url: Some(hops[idx].to_string()),
            })
        } else {
            Ok(curl::ProbeResponse {
                status_code: 200,
                redirect_url: None,
            })
        }
    })
    .unwrap_or_else(|e| panic!("5 hops should succeed: {e}"));
    assert_eq!(res.hops, 5);
    assert_eq!(res.final_host, "cas-bridge.xethub.hf.co");
    assert_eq!(
        seen_auth,
        vec![
            ("hf.co".into(), true),
            ("huggingface.co".into(), true),
            ("cdn-lfs.huggingface.co".into(), false),
            ("cdn-lfs-us-1.huggingface.co".into(), false),
            ("cdn-lfs-eu-1.huggingface.co".into(), false),
            ("cas-bridge.xethub.hf.co".into(), false),
        ]
    );

    let too_many = curl::resolve_redirects_with(
        "https://huggingface.co/a",
        curl::DOWNLOAD_ALLOWLIST,
        |_, _| {
            Ok(curl::ProbeResponse {
                status_code: 302,
                redirect_url: Some("https://cdn-lfs.huggingface.co/loop".into()),
            })
        },
    )
    .err()
    .unwrap_or_else(|| panic!("expected >5 hops error"));
    assert_eq!(too_many.exit_code(), 1);
    assert!(too_many.message().contains("too many redirects"));

    let evil = curl::resolve_redirects_with(
        "https://huggingface.co/a",
        curl::DOWNLOAD_ALLOWLIST,
        |_, _| {
            Ok(curl::ProbeResponse {
                status_code: 302,
                redirect_url: Some("https://attacker.invalid/pwn.gguf".into()),
            })
        },
    )
    .err()
    .unwrap_or_else(|| panic!("expected redirect refusal"));
    assert_eq!(evil.exit_code(), 2);
    assert_eq!(
        evil.message(),
        "models pull: REFUSED: host 'attacker.invalid' is not in the HTTPS allowlist"
    );
}

#[test]
fn curl_hf_token_rejects_forbidden_chars() {
    for bad in ["hf_a\nb", "hf_a\rb", "hf_a\0b", "hf_a\"b", "hf_a\\b"] {
        let err = curl::build_auth_stdin_config("huggingface.co", Some(bad))
            .err()
            .unwrap_or_else(|| panic!("expected token refusal for {bad:?}"));
        assert_eq!(err.exit_code(), 2);
        assert_eq!(
            err.message(),
            "models pull: REFUSED: HF_TOKEN contains forbidden control/quote chars"
        );
    }
    let ok = curl::build_auth_stdin_config("huggingface.co", Some("hf_safe_Token-123.45"))
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        ok.as_deref(),
        Some("header = \"Authorization: Bearer hf_safe_Token-123.45\"\n")
    );
}

#[test]
fn curl_symlink_and_nofollow_refusals() {
    for bad_name in ["", ".", "..", "../evil.gguf", "a/b.gguf", "a\\b.gguf", "a:b.gguf", "a\0b", "a\nb"] {
        let err = curl::validate_safe_filename(bad_name)
            .err()
            .unwrap_or_else(|| panic!("expected unsafe filename refusal for {bad_name:?}"));
        assert_eq!(err.exit_code(), 2);
        assert_eq!(
            err.message(),
            format!("models pull: REFUSED: unsafe path or symlink at '{bad_name}'")
        );
    }

    let td = TempDir::new("symlink");
    let real = td.0.join("real.txt");
    if let Err(e) = fs::write(&real, b"hello") {
        panic!("write real: {e}");
    }
    let part_link = td.0.join("model.gguf.part");
    if let Err(e) = symlink(&real, &part_link) {
        panic!("symlink part: {e}");
    }
    let err = curl::open_part_nofollow(&part_link, true)
        .err()
        .unwrap_or_else(|| panic!("expected symlink refusal on .part"));
    assert_eq!(err.exit_code(), 2);
    assert_eq!(
        err.message(),
        format!("models pull: REFUSED: unsafe path or symlink at '{}'", part_link.display())
    );

    let final_link = td.0.join("dest.gguf");
    let good_part = td.0.join("dest.gguf.part");
    if let Err(e) = fs::write(&good_part, b"payload") {
        panic!("write good_part: {e}");
    }
    if let Err(e) = symlink(&real, &final_link) {
        panic!("symlink final: {e}");
    }
    let err2 = curl::verify_and_commit_part(&good_part, &final_link, "dest.gguf", None)
        .err()
        .unwrap_or_else(|| panic!("expected symlink refusal on final_path"));
    assert_eq!(err2.exit_code(), 2);
    assert_eq!(
        err2.message(),
        format!("models pull: REFUSED: unsafe path or symlink at '{}'", final_link.display())
    );
}

#[test]
fn curl_part_sha256_mismatch_unlinks_and_match_renames_atomically() {
    const CHILD: &str = "RMX_CLI_HOSTMEM_TEST_CHILD";
    if std::env::var_os(CHILD).is_some() {
        check_curl_part_sha256_mismatch_unlinks_and_match_renames_atomically();
    } else {
        // HOSTMEM_LIVE is process-wide and other bin/cli unit tests may allocate or drop HostMem.
        let exe = std::env::current_exe()
            .unwrap_or_else(|e| panic!("resolve current test executable: {e}"));
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "cli::s1_tests::curl_part_sha256_mismatch_unlinks_and_match_renames_atomically",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap_or_else(|e| panic!("spawn isolated child test: {e}"));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
    }
}

fn check_curl_part_sha256_mismatch_unlinks_and_match_renames_atomically() {
    let td = TempDir::new("sha256");
    let filename = "streaming-test.gguf";
    let final_path = td.0.join(filename);
    let part_path = td.0.join(format!("{filename}.part"));

    // Multi-MiB payload exercises streaming Sha256::update_file (1 MiB chunks) with zero HostMem allocs.
    let live_before = kernels::metal::HOSTMEM_LIVE.load(Ordering::SeqCst);
    assert_eq!(live_before, 0, "isolated child must start with zero live HostMem");
    let payload: Vec<u8> = (0..(2 * STREAM_CHUNK_BYTES + 4099))
        .map(|i| (i.wrapping_mul(73) & 0xff) as u8)
        .collect();
    let good_sha = sha256_hex(&payload);
    let bad_sha = "0".repeat(64);

    if let Err(e) = fs::write(&part_path, &payload) {
        panic!("write part: {e}");
    }
    let err = curl::verify_and_commit_part(&part_path, &final_path, filename, Some(&bad_sha))
        .err()
        .unwrap_or_else(|| panic!("expected sha256 mismatch error"));
    assert_eq!(err.exit_code(), 1);
    assert_eq!(
        err.message(),
        format!(
            "models pull: ERROR: sha256 mismatch for {filename} (expected {bad_sha}, got {good_sha}); removed partial file"
        )
    );
    assert!(!part_path.exists(), ".part MUST be unlinked on sha256 mismatch");
    assert!(!final_path.exists(), "final file MUST NOT be created on mismatch");

    if let Err(e) = fs::write(&part_path, &payload) {
        panic!("write part 2: {e}");
    }
    let ok = curl::verify_and_commit_part(&part_path, &final_path, filename, Some(&good_sha))
        .unwrap_or_else(|e| panic!("expected sha256 match: {e}"));
    assert_eq!(ok.sha256, good_sha);
    assert_eq!(ok.bytes as usize, payload.len());
    assert!(!part_path.exists());
    assert!(final_path.is_file());
    let committed = fs::read(&final_path).unwrap_or_else(|e| panic!("read final: {e}"));
    assert_eq!(committed.len(), payload.len());
    assert_eq!(
        kernels::metal::HOSTMEM_LIVE.load(Ordering::SeqCst),
        live_before,
        "streaming SHA-256 verification must not leak HostMem"
    );
}

#[test]
fn doctor_json_zero_network_and_none_probe_fallback_note() {
    let td = TempDir::new("none-probe");
    let facts = preflight::Facts {
        gpu: "Apple M3 Ultra".into(),
        recommended_working_set: 64 * GIB,
        physical_memory: Some(96 * GIB),
        wired_limit_mb: Some(0),
        wired_limit_bytes: None,
        reclaimable_bytes: Some(70 * GIB),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    };
    let report = doctor::build_report_with(
        "Apple M3 Ultra".into(),
        "Mac15,14".into(),
        "15.4".into(),
        "24E248".into(),
        Some(28),
        facts,
        None,
        None,
        td.0.clone(),
    );
    assert!(
        report
            .stderr_notes
            .iter()
            .any(|n| n == "doctor: note: host swap/footprint probe unavailable; continuing"),
        "missing exact fallback note: {:?}",
        report.stderr_notes
    );
    assert!(
        report
            .wired_limit_guidance
            .as_deref()
            .is_some_and(|g| g.contains("sudo sysctl iogpu.wired_limit_mb=86016"))
    );

    let js = doctor::render_json(&report);
    let parsed = json::parse(&js).unwrap_or_else(|e| panic!("invalid doctor json: {e}"));
    let host = parsed.get("host").unwrap_or_else(|| panic!("missing host"));
    assert_eq!(host.get("swap_probe_available").and_then(Json::as_bool), Some(false));
    assert_eq!(host.get("footprint_probe_available").and_then(Json::as_bool), Some(false));
    assert!(host.get("swap_used_bytes").is_some_and(Json::is_null));
    assert!(host.get("self_phys_footprint_bytes").is_some_and(Json::is_null));
    assert_eq!(host.get("ram_gb").and_then(Json::as_u64), Some(96));
}

#[test]
fn doctor_fit_tiers_and_header_only_inventory() {
    let facts = preflight::Facts {
        gpu: "Apple M4 Max".into(),
        recommended_working_set: 36 * GIB,
        physical_memory: Some(48 * GIB),
        wired_limit_mb: Some(36 * 1024),
        wired_limit_bytes: Some(36 * GIB),
        reclaimable_bytes: Some(40 * GIB),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    };
    assert_eq!(doctor::classify_fit(20 * GIB, "gguf", &facts), doctor::FitTier::Fits);
    assert_eq!(doctor::classify_fit(33 * GIB, "gguf", &facts), doctor::FitTier::Tight);
    assert_eq!(doctor::classify_fit(60 * GIB, "gguf", &facts), doctor::FitTier::SsdOffload);
    assert_eq!(doctor::classify_fit(60 * GIB, "safetensors", &facts), doctor::FitTier::TooLarge);
    assert_eq!(doctor::classify_fit(120 * GIB, "gguf", &facts), doctor::FitTier::TooLarge);

    let td = TempDir::new("scan");
    let st_dir = td.0.join("tiny-st");
    if let Err(e) = fs::create_dir_all(&st_dir) {
        panic!("mkdir st: {e}");
    }
    if let Err(e) = fs::write(
        st_dir.join("config.json"),
        r#"{"model_type":"qwen3","max_position_embeddings":32768,"torch_dtype":"bfloat16"}"#,
    ) {
        panic!("write config: {e}");
    }
    if let Err(e) = fs::write(st_dir.join("model.safetensors"), b"0123456789abcdef") {
        panic!("write st: {e}");
    }
    if let Err(e) = fs::write(td.0.join("incomplete.gguf.part"), b"partial") {
        panic!("write part: {e}");
    }
    if let Err(e) = fs::write(td.0.join("split-00002-of-00002.gguf"), b"shard2") {
        panic!("write shard2: {e}");
    }
    // Minimal valid GGUF v3 header (0 tensors, 4 metadata keys) exercised via Gguf::open_header_only.
    let gguf_path = td.0.join("synth-qwen3.gguf");
    let mut gguf_bytes = Vec::new();
    gguf_bytes.extend_from_slice(b"GGUF");
    gguf_bytes.extend_from_slice(&3u32.to_le_bytes());
    gguf_bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
    gguf_bytes.extend_from_slice(&4u64.to_le_bytes()); // metadata_kv_count
    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    push_str(&mut gguf_bytes, "general.architecture");
    gguf_bytes.extend_from_slice(&8u32.to_le_bytes()); // STRING
    push_str(&mut gguf_bytes, "qwen3");
    push_str(&mut gguf_bytes, "general.name");
    gguf_bytes.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut gguf_bytes, "Synth-Qwen3");
    push_str(&mut gguf_bytes, "general.file_type");
    gguf_bytes.extend_from_slice(&4u32.to_le_bytes()); // U32
    gguf_bytes.extend_from_slice(&15u32.to_le_bytes()); // Q4_K_M
    push_str(&mut gguf_bytes, "qwen3.context_length");
    gguf_bytes.extend_from_slice(&4u32.to_le_bytes()); // U32
    gguf_bytes.extend_from_slice(&4096u32.to_le_bytes());
    while !gguf_bytes.len().is_multiple_of(32) {
        gguf_bytes.push(0);
    }
    if let Err(e) = fs::write(&gguf_path, &gguf_bytes) {
        panic!("write synth gguf: {e}");
    }

    let found = doctor::scan_local_models(&td.0, &facts);
    assert_eq!(found.len(), 2, "expected gguf + safetensors models, got {found:?}");
    let gg = found
        .iter()
        .find(|m| m.format == "gguf")
        .unwrap_or_else(|| panic!("missing gguf entry"));
    assert_eq!(gg.name, "Synth-Qwen3");
    assert_eq!(gg.arch.as_deref(), Some("qwen3"));
    assert_eq!(gg.quant.as_deref(), Some("Q4_K_M"));
    assert_eq!(gg.context_length, Some(4096));
    assert!(gg.header_ok);
    let st = found
        .iter()
        .find(|m| m.format == "safetensors")
        .unwrap_or_else(|| panic!("missing safetensors entry"));
    assert_eq!(st.arch.as_deref(), Some("qwen3"));
    assert_eq!(st.context_length, Some(32768));
    assert!(st.header_ok);
}

#[test]
fn models_pull_dry_run_zero_network_and_local_ops() {
    let td = TempDir::new("models");
    let plan = models::prepare_pull_plan("qwen3-8b", &td.0, None, Some("hf_valid_tok"))
        .unwrap_or_else(|e| panic!("plan failed: {e}"));
    assert_eq!(plan.catalog_id.as_deref(), Some("qwen3-8b"));
    assert_eq!(plan.host, "huggingface.co");
    assert!(plan.send_hf_token);
    let js = models::render_pull_plan_json(&plan, true);
    let parsed = json::parse(&js).unwrap_or_else(|e| panic!("invalid plan json: {e}"));
    assert_eq!(parsed.get("dry_run").and_then(Json::as_bool), Some(true));

    let cdn = models::prepare_pull_plan(
        "https://cdn-lfs.huggingface.co/repos/abc/custom.gguf",
        &td.0,
        Some(&"a".repeat(64)),
        Some("hf_valid_tok"),
    )
    .unwrap_or_else(|e| panic!("cdn plan failed: {e}"));
    assert!(!cdn.send_hf_token);

    let bad_host = models::prepare_pull_plan("https://evil.example/model.gguf", &td.0, None, None)
        .err()
        .unwrap_or_else(|| panic!("expected host refusal"));
    assert_eq!(bad_host.exit_code(), 2);
    assert_eq!(
        bad_host.message(),
        "models pull: REFUSED: host 'evil.example' is not in the HTTPS allowlist"
    );

    let bad_tok = models::prepare_pull_plan("qwen3-8b", &td.0, None, Some("bad\"token"))
        .err()
        .unwrap_or_else(|| panic!("expected token refusal"));
    assert_eq!(bad_tok.exit_code(), 2);
    assert_eq!(
        bad_tok.message(),
        "models pull: REFUSED: HF_TOKEN contains forbidden control/quote chars"
    );

    // Local resolve + rm
    let st_dir = td.0.join("demo-qwen");
    if let Err(e) = fs::create_dir_all(&st_dir) {
        panic!("mkdir: {e}");
    }
    if let Err(e) = fs::write(
        st_dir.join("config.json"),
        r#"{"model_type":"qwen3","max_position_embeddings":8192}"#,
    ) {
        panic!("write config: {e}");
    }
    if let Err(e) = fs::write(st_dir.join("model.safetensors"), b"weights") {
        panic!("write weights: {e}");
    }
    let facts = preflight::Facts {
        gpu: "Apple M3".into(),
        recommended_working_set: 16 * GIB,
        physical_memory: Some(24 * GIB),
        ..preflight::Facts::default()
    };
    let found = models::resolve_local_model("demo-qwen", &td.0, &facts)
        .unwrap_or_else(|| panic!("expected demo-qwen"));
    assert_eq!(found.format, "safetensors");
    let removed = models::remove_local_model(&found.path).unwrap_or_else(|e| panic!("rm: {e}"));
    assert_eq!(removed, vec![st_dir.clone()]);
    assert!(!st_dir.exists());
}

#[test]
fn models_resolve_and_rm_refuse_non_model_directories_and_bound_shard_count() {
    let td = TempDir::new("non-model-dir");
    let models_dir = td.0.join("models");
    let plain_dir = td.0.join("not-a-model");
    if let Err(e) = fs::create_dir_all(&models_dir).and_then(|()| fs::create_dir_all(&plain_dir)) {
        panic!("mkdir: {e}");
    }
    let sentinel = plain_dir.join("important.txt");
    if let Err(e) = fs::write(&sentinel, b"do not delete") {
        panic!("write sentinel: {e}");
    }

    let facts = preflight::Facts {
        gpu: "Apple M3".into(),
        recommended_working_set: 16 * GIB,
        physical_memory: Some(24 * GIB),
        ..preflight::Facts::default()
    };

    // 1. Direct path to plain non-model dir and "." must NOT resolve as a model.
    assert_eq!(models::resolve_local_model(&plain_dir.display().to_string(), &models_dir, &facts), None);
    assert_eq!(models::resolve_local_model(".", &models_dir, &facts), None);

    // 2. When a non-model directory exists in CWD (e.g. "crates"), resolve_local_model skips it
    //    and falls through to models_dir to find a matching model there.
    let colliding = models_dir.join("crates");
    if let Err(e) = fs::create_dir_all(&colliding)
        .and_then(|()| fs::write(colliding.join("config.json"), r#"{"model_type":"qwen3"}"#))
        .and_then(|()| fs::write(colliding.join("model.safetensors"), b"weights"))
    {
        panic!("setup colliding model: {e}");
    }
    let resolved = models::resolve_local_model("crates", &models_dir, &facts)
        .unwrap_or_else(|| panic!("expected fallthrough to models_dir/crates"));
    assert_eq!(resolved.path, colliding);

    // 3. Defense-in-depth: remove_local_model refuses a plain non-model directory without deleting it.
    let err = models::remove_local_model(&plain_dir)
        .err()
        .unwrap_or_else(|| panic!("expected refusal on non-model directory"));
    assert_eq!(err.exit_code(), 2);
    assert_eq!(
        err.message(),
        format!("models rm: REFUSED: unsafe path or symlink at '{}'", plain_dir.display())
    );
    assert!(sentinel.is_file(), "non-model directory contents must remain intact");

    // 4. Crafted huge split-shard suffix does not loop billions of times.
    let crafted = models_dir.join("huge-00001-of-4294967295.gguf");
    if let Err(e) = fs::write(&crafted, b"stub") {
        panic!("write crafted: {e}");
    }
    let removed = models::remove_local_model(&crafted).unwrap_or_else(|e| panic!("rm crafted: {e}"));
    assert_eq!(removed, vec![crafted.clone()]);
    assert!(!crafted.exists());
}
