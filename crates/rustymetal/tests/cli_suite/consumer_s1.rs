#![allow(clippy::unwrap_used, clippy::expect_used)]
//! End-to-end CLI tests for `consumer-dx-s1`: `doctor`, `models`, and `config`.

use rustymetal::json::{self, Json};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "rustymetal-s1-cli-{tag}-{}-{n}",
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

#[test]
fn cli_help_and_version_invariants_for_s1_subcommands() {
    let ver = Command::new(bin()).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).starts_with("rustymetal "));

    for args in [
        &["doctor", "--help"][..],
        &["models", "--help"][..],
        &["models", "list", "--help"][..],
        &["models", "pull", "--help"][..],
        &["models", "use", "--help"][..],
        &["models", "info", "--help"][..],
        &["models", "rm", "--help"][..],
        &["config", "--help"][..],
    ] {
        let out = Command::new(bin()).args(args).output().unwrap();
        assert!(out.status.success(), "{args:?} exited {:?}", out.status);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("usage:"), "{args:?} missing usage: {stdout}");
    }
}

#[test]
fn cli_config_set_show_masking_and_unknown_key_exit_code() {
    let td = TempDir::new("config");
    let xdg = td.0.join("xdg");
    let models = td.0.join("models");
    fs::create_dir_all(&models).unwrap();

    // Set api_key via CLI -> file must be 0600, show/get must mask plaintext
    let secret = "sk-cli-secret-token-1234";
    let set = Command::new(bin())
        .args(["config", "set", "api_key", secret])
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert!(set.status.success(), "stderr: {}", String::from_utf8_lossy(&set.stderr));
    assert!(!String::from_utf8_lossy(&set.stdout).contains(secret));

    let cfg_path = xdg.join("rustymetal").join("config.json");
    let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);

    let show = Command::new(bin())
        .args(["config", "show", "--json"])
        .env("XDG_CONFIG_HOME", &xdg)
        .env("RUSTYMETAL_MODELS_DIR", &models)
        .env_remove("RUSTYMETAL_API_KEY")
        .output()
        .unwrap();
    assert!(show.status.success());
    let stdout = String::from_utf8_lossy(&show.stdout);
    assert!(!stdout.contains(secret), "secret leaked: {stdout}");
    let doc = json::parse(&stdout).unwrap();
    assert_eq!(doc.get("api_key").and_then(Json::as_str), Some("***"));
    assert_eq!(doc.get("api_key_set").and_then(Json::as_bool), Some(true));
    assert_eq!(
        doc.get("models_dir").and_then(Json::as_str),
        Some(models.to_string_lossy().as_ref())
    );

    // Unknown key in config.json exits 1 with exact error string
    fs::write(&cfg_path, r#"{"schema_version": 1, "mystery": 42}"#).unwrap();
    let bad = Command::new(bin())
        .args(["config", "show"])
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert_eq!(
        stderr.trim(),
        format!("config: unknown key \"mystery\" in {}", cfg_path.display())
    );
}

#[test]
fn cli_doctor_json_and_models_workflow_zero_network() {
    let td = TempDir::new("workflow");
    let xdg = td.0.join("xdg");
    let models = td.0.join("models");
    let st_dir = models.join("demo-qwen3");
    fs::create_dir_all(&st_dir).unwrap();
    fs::write(
        st_dir.join("config.json"),
        r#"{"model_type":"qwen3","max_position_embeddings":32768,"torch_dtype":"bfloat16"}"#,
    )
    .unwrap();
    fs::write(st_dir.join("model.safetensors"), b"fake-weights-bytes").unwrap();

    // 1. doctor --json (zero network)
    let doc_out = Command::new(bin())
        .args(["doctor", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert!(
        doc_out.status.success(),
        "doctor failed: {}",
        String::from_utf8_lossy(&doc_out.stderr)
    );
    let doc_json = json::parse(&String::from_utf8_lossy(&doc_out.stdout)).unwrap();
    assert_eq!(doc_json.get("models").and_then(Json::as_array).map(<[Json]>::len), Some(1));

    // 2. models list --catalog --json
    let cat_out = Command::new(bin())
        .args(["models", "list", "--catalog", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert!(cat_out.status.success());
    let cat_json = json::parse(&String::from_utf8_lossy(&cat_out.stdout)).unwrap();
    assert!(
        cat_json
            .get("catalog")
            .and_then(Json::as_array)
            .is_some_and(|a| a.len() >= 8)
    );

    // 3. models pull --dry-run --json (zero network)
    let dry = Command::new(bin())
        .args(["models", "pull", "qwen3-8b", "--dry-run", "--json", "--dest"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("HF_TOKEN")
        .output()
        .unwrap();
    assert!(dry.status.success(), "stderr: {}", String::from_utf8_lossy(&dry.stderr));
    let dry_json = json::parse(&String::from_utf8_lossy(&dry.stdout)).unwrap();
    assert_eq!(dry_json.get("dry_run").and_then(Json::as_bool), Some(true));
    assert_eq!(dry_json.get("host").and_then(Json::as_str), Some("huggingface.co"));

    // 4. models pull disallowed host exits 2 with exact refusal string
    let refused = Command::new(bin())
        .args(["models", "pull", "https://evil.example/model.gguf", "--dry-run", "--dest"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert_eq!(refused.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&refused.stderr).trim(),
        "models pull: REFUSED: host 'evil.example' is not in the HTTPS allowlist"
    );

    // 5. models pull bad HF_TOKEN exits 2 with exact refusal string
    let bad_tok = Command::new(bin())
        .args(["models", "pull", "qwen3-8b", "--dry-run", "--dest"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HF_TOKEN", "hf_bad\nline")
        .output()
        .unwrap();
    assert_eq!(bad_tok.status.code(), Some(2));
    assert_eq!(
        String::from_utf8_lossy(&bad_tok.stderr).trim(),
        "models pull: REFUSED: HF_TOKEN contains forbidden control/quote chars"
    );

    // 6. models use + models info + models list + models rm (--yes required on non-TTY)
    let use_out = Command::new(bin())
        .args(["models", "use", "demo-qwen3", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert!(use_out.status.success(), "stderr: {}", String::from_utf8_lossy(&use_out.stderr));

    let info_out = Command::new(bin())
        .args(["models", "info", "demo-qwen3", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert!(info_out.status.success());
    let info_json = json::parse(&String::from_utf8_lossy(&info_out.stdout)).unwrap();
    assert_eq!(info_json.get("arch").and_then(Json::as_str), Some("qwen3"));
    assert_eq!(info_json.get("default").and_then(Json::as_bool), Some(true));

    // Non-TTY rm without --yes refuses with exit 2
    let rm_no_yes = Command::new(bin())
        .args(["models", "rm", "demo-qwen3", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert_eq!(rm_no_yes.status.code(), Some(2));
    assert!(st_dir.exists());

    // rm --yes removes it cleanly
    let rm_yes = Command::new(bin())
        .args(["models", "rm", "demo-qwen3", "--yes", "--json", "--models-dir"])
        .arg(&models)
        .env("XDG_CONFIG_HOME", &xdg)
        .output()
        .unwrap();
    assert!(rm_yes.status.success(), "stderr: {}", String::from_utf8_lossy(&rm_yes.stderr));
    assert!(!st_dir.exists());
}
