//! CLI flag-interaction and load-time refusal matrix for `rustymetal serve --paged-kv`.
//! Kept in its own module under `tests/cli_suite/` so `cli_matrix.rs` stays untouched.

use super::run_code;
use rustymetal::kvcache::{KV_BLOCK_SIZE, KvCacheConfig};
use rustymetal::nn::ArchId;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::paged::{check_paged_pool_budget, validate_paged_kv_model};

#[test]
fn cli_matrix_serve_paged_kv_interactions() {
    // Default Fast-tier GPU `--paged-kv` (single-model and multi-`-m`) is now allowed and
    // proceeds past CLI flag validation to model loading (fails on nonexistent file, not Fast refusal).
    for args in [
        &["--paged-kv", "/tmp/nonexistent.gguf"][..],
        &["--paged-kv", "--attn", "flash", "/tmp/nonexistent.gguf"][..],
        &["--paged-kv", "--exact", "--attn", "flash", "/tmp/nonexistent.gguf"][..],
        &["--paged-kv", "--cpu", "--attn", "flash", "/tmp/nonexistent.gguf"][..],
        &["--port", "0", "--paged-kv", "-m", "a=/tmp/a.gguf", "-m", "b=/tmp/b.gguf"][..],
        &["--port", "0", "--paged-kv", "--attn", "flash", "-m", "a=/tmp/a.gguf", "-m", "b=/tmp/b.gguf"][..],
        &["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-sparse-top-k", "32", "/tmp/nonexistent.gguf"][..],
        &["--paged-kv", "--fast", "--kv-quant", "tq-k4v2", "/tmp/nonexistent.gguf"][..],
        &["--paged-kv", "--fast", "--kv-quant", "tq-k3v2", "/tmp/nonexistent.gguf"][..],
    ] {
        let mut argv = vec!["serve"];
        argv.extend_from_slice(args);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(1), "{argv:?}: expected load error (exit 1), stderr={stderr}");
        assert!(
            !stderr.contains("Fast-tier paged KV is not supported"),
            "{argv:?}: Fast-tier refusal should be lifted: {stderr}"
        );
    }

    for (args, want_code, want_msg) in [
        (
            &["--paged-kv", "--kv-quant", "tq4", "--kv-dtype", "f32", "/tmp/nonexistent.gguf"][..],
            2,
            "sealed KV requires --kv-dtype bf16, f16 or default",
        ),
        (
            &["--paged-kv", "--kv-quant", "tq4", "--no-kv-tq4-protect-boundaries", "/tmp/nonexistent.gguf"][..],
            2,
            "--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4",
        ),
        (
            &["--paged-kv", "--kv-sparse-top-k", "8", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with --kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2",
        ),
        (
            &["--paged-kv", "--cpu", "--kv-sparse-top-k", "8", "--kv-quant", "tq4", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with --kv-sparse-top-k requires --fast on GPU",
        ),
        (
            &["--paged-kv", "--cpu", "--kv-quant", "tq-k4v2", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with sealed KV quantization requires --fast on GPU",
        ),
        (
            &["--paged-kv", "--exact", "--kv-quant", "tq-k3v2", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with sealed KV quantization requires --fast on GPU",
        ),
        (
            &["--paged-kv", "--exact", "--embeddings", "/tmp/nonexistent.gguf"][..],
            2,
            "--embeddings cannot be combined with --paged-kv",
        ),
        (
            &["--paged-kv", "--exact", "--kv-quant", "tq4", "--kv-sparse-top-k", "16", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with --kv-sparse-top-k requires --fast on GPU",
        ),
        (
            &["--paged-kv", "--exact", "--kv-quant", "tq-k4v2", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with sealed KV quantization requires --fast on GPU",
        ),
        (
            &["--paged-kv", "--cpu", "--kv-quant", "tq-k3v2", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv with sealed KV quantization requires --fast on GPU",
        ),
        (
            &["--paged-kv", "--exact", "--kv-quant", "q8", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv supports only --kv-quant none, tq4, tq-k8v4, tq-k4v2, or tq-k3v2",
        ),
        (
            &["--paged-kv", "--exact", "--kv-quant", "auto", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv supports only --kv-quant none, tq4, tq-k8v4, tq-k4v2, or tq-k3v2",
        ),
        (
            &["--paged-kv", "--exact", "--kv-window", "128", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --kv-window or --kv-sinks",
        ),
        (
            &["--paged-kv", "--exact", "--low-mem", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --low-mem",
        ),
        (
            &["--paged-kv", "--exact", "--context-shift", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --context-shift",
        ),
        (
            &["--paged-kv", "--exact", "--slot-save-path", "/tmp/s", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --slot-save-path or --cache-disk",
        ),
        (
            &["--paged-kv", "--exact", "--cache-disk", "/tmp/c", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --slot-save-path or --cache-disk",
        ),
        (
            &["--paged-kv", "--exact", "--draft-model", "/tmp/d.gguf", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            &["--paged-kv", "--exact", "--draft-head", "/tmp/h.gguf", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            &["--paged-kv", "--exact", "--spec-ngram", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            &["--paged-kv", "--exact", "--mtp", "2", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            &["--paged-kv", "--exact", "--mtp-model", "/tmp/mtp.gguf", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            &["--paged-kv", "--exact", "--mmproj", "/tmp/mm.gguf", "/tmp/nonexistent.gguf"][..],
            2,
            "--paged-kv cannot be combined with --mmproj (non-causal vision/audio spans are not supported)",
        ),
        (
            &["--models-config", "/tmp/nonexistent.json", "--paged-kv"][..],
            2,
            r#"--paged-kv (set "paged_kv" in the file, per model or under "defaults")"#,
        ),
        // Multi-`-m` inherits `--paged-kv` and enforces per-model mmproj checks.
        (
            &["--paged-kv", "--exact", "-m", "a=/tmp/a.gguf,mmproj=/tmp/mm.gguf"][..],
            2,
            "--paged-kv cannot be combined with --mmproj (non-causal vision/audio spans are not supported)",
        ),
    ] {
        let mut argv = vec!["serve"];
        argv.extend_from_slice(args);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(want_code), "{argv:?}: stderr={stderr}");
        assert!(stderr.contains(want_msg), "{argv:?}: want {want_msg:?} in {stderr}");
    }
}

#[test]
fn paged_kv_caps_and_model_refusals_and_budget() {
    // Nemotron-H advertises dense Exact paging at the architecture level.
    // Loaded capabilities still reject attention-free Mamba models.
    assert!(ArchId::Llama4.base_caps().kv.supports_paged_kv);
    assert!(ArchId::Standard.base_caps().kv.supports_paged_kv);
    assert!(ArchId::MiniCpm5.base_caps().kv.supports_paged_kv);
    assert!(ArchId::Qwen35Hybrid.base_caps().kv.supports_paged_kv);
    assert!(ArchId::Lfm2.base_caps().kv.supports_paged_kv);
    assert!(ArchId::NemotronH.base_caps().kv.supports_paged_kv);
    assert!(ArchId::MuseGlimmer.base_caps().kv.supports_paged_kv);
    assert!(!ArchId::Qwen4.base_caps().kv.supports_paged_kv);

    // Budget refusal string check on a tiny synthetic model with tight usable override.
    let tmp = crate::TmpPath::dir("paged-kv-budget", "m");
    crate::write_tiny_model(&tmp);
    let mut model = rustymetal::nn::LlamaModel::load(&tmp, rustymetal::Device::Cpu).unwrap();
    let cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    let kv = KvCacheConfig::default();
    validate_paged_kv_model(&model, &cfg, &kv).unwrap();

    // Residual steering refused with pinned string.
    let target = rustymetal::Array::from_slice(
        &vec![0.0f32; model.config.hidden_size],
        &[model.config.hidden_size],
        rustymetal::Device::Cpu,
    )
    .unwrap();
    model.steer = Some(rustymetal::steer::ResidualSteer {
        layer: 0,
        position: rustymetal::steer::PositionTarget::All,
        op: rustymetal::steer::SteerOp::BlendTarget { target, alpha: 0.5 },
    });
    let err = validate_paged_kv_model(&model, &cfg, &kv).unwrap_err();
    assert_eq!(
        err,
        rustymetal::Error::Unsupported("--paged-kv cannot be combined with residual steering".into())
    );
    model.steer = None;

    // Pool budget exceeded reports exact MiB/blocks/KiB/usable format.
    let err = check_paged_pool_budget(&model, &kv, 4, 0, Some(1)).unwrap_err();
    assert!(
        matches!(
            &err,
            rustymetal::Error::Unsupported(m)
                if m.starts_with("--paged-kv: pool requires ")
                    && m.contains(" MiB (4 blocks x ")
                    && m.contains(" KiB), exceeding usable memory budget ")
        ),
        "unexpected budget refusal: {err}"
    );
    let bytes = check_paged_pool_budget(&model, &kv, 4, 0, Some(1 << 30)).unwrap();
    assert!(bytes >= KV_BLOCK_SIZE);
}


#[cfg(target_os = "macos")]
#[test]
fn cli_serve_single_model_paged_sparse_accepts_d80() {
    use super::serve_listening_details;
    use std::{fs, process::{Command, Stdio}, time::{Duration, Instant}};
    let root = crate::TmpPath::dir("paged-sparse-d80", "model");
    super::tiny_model::write_tiny_model_with_head_dim(&root, 80);
    let log = root.join("serve.log");
    let mut child = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["serve", "--host", "127.0.0.1", "--port", "0", "--ctx-size", "1024", "--slots", "1",
            "--paged-kv", "--kv-quant", "tq4", "--kv-sparse-top-k", "8"])
        .arg(&*root)
        .stdout(Stdio::null()).stderr(fs::File::create(&log).unwrap()).spawn().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
        if serve_listening_details(&fs::read_to_string(&log).unwrap()).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    child.wait().unwrap();
    let stderr = fs::read_to_string(log).unwrap();
    assert!(serve_listening_details(&stderr).is_some(), "{stderr}");
    assert!(stderr.contains("paged_kv=true (blocks=16, block_size=64)"), "{stderr}");
}

#[test]
fn cli_matrix_serve_kv_spill_flags_fail_closed() {
    // Valid combination with --paged-kv + sealed KV on Fast GPU (including --flag=value form) proceeds past CLI validation to model load (exit 1).
    let (code, _, stderr) = run_code(&[
        "serve", "--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-sparse-top-k", "16",
        "--kv-spill-dir=/tmp/rmx-spill-test", "--kv-gpu-pages=8", "--kv-spill-kappa=2",
        "--no-spill-deterministic", "--no-kv-spill-transcode-v2b", "/tmp/nonexistent.gguf",
    ]);
    assert_eq!(code, Some(1), "valid spill flags should pass CLI validation: {stderr}");

    for (args, want_msg) in [
        (&["--kv-gpu-pages", "8", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--kv-spill-dir", "/tmp/s", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--kv-spill-kappa", "4", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--no-spill-deterministic", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--no-kv-spill-transcode-v2b", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--paged-kv", "--kv-gpu-pages", "8", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--paged-kv", "--exact", "--kv-quant", "tq4", "--kv-gpu-pages", "8", "/tmp/nonexistent.gguf"][..], "KV spill flags (--kv-spill-*) require --paged-kv with sealed KV"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-gpu-pages", "0", "/tmp/nonexistent.gguf"][..], "--kv-gpu-pages must be >= 1"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-spill-kappa", "0", "/tmp/nonexistent.gguf"][..], "--kv-spill-kappa must be >= 1"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-spill-dir", "", "/tmp/nonexistent.gguf"][..], "--kv-spill-dir must not be empty"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-gpu-pages", "abc", "/tmp/nonexistent.gguf"][..], "--kv-gpu-pages: expected a positive integer"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-spill-kappa", "abc", "/tmp/nonexistent.gguf"][..], "--kv-spill-kappa: expected a positive integer"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--kv-spill-kappa", "4", "/tmp/nonexistent.gguf"][..], "require --kv-spill-dir or --kv-gpu-pages"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--no-spill-deterministic", "/tmp/nonexistent.gguf"][..], "require --kv-spill-dir or --kv-gpu-pages"),
        (&["--paged-kv", "--fast", "--kv-quant", "tq4", "--no-kv-spill-transcode-v2b", "/tmp/nonexistent.gguf"][..], "require --kv-spill-dir or --kv-gpu-pages"),
    ] {
        let mut argv = vec!["serve"];
        argv.extend_from_slice(args);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(2), "{argv:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert!(stderr.contains(want_msg), "{argv:?}: want {want_msg:?} in {stderr}");
    }
}

#[test]
fn router_config_parses_and_validates_kv_spill_fields() {
    use rustymetal::serve::config::{check_models_config_cli_flags, parse_router_config_json};
    use std::path::Path;
    let ok = parse_router_config_json(r#"{
        "defaults": {
            "paged_kv": true,
            "kv_quant": "tq4",
            "kv_sparse_top_k": 16,
            "kv_spill_dir": "/tmp/spill-root",
            "kv_gpu_pages": 32,
            "kv_spill_kappa": 3,
            "spill_deterministic": false,
            "kv_spill_transcode_v2b": false
        },
        "models": [
            { "alias": "a", "path": "/tmp/a.gguf" },
            { "alias": "b", "path": "/tmp/b.gguf" }
        ]
    }"#).unwrap();
    let sp_a = &ok.models[0].serve.persist.kv_spill;
    let sp_b = &ok.models[1].serve.persist.kv_spill;
    assert_eq!(sp_a.spill_dir.as_deref(), Some(Path::new("/tmp/spill-root/a")));
    assert_eq!(sp_b.spill_dir.as_deref(), Some(Path::new("/tmp/spill-root/b")));
    assert_eq!(sp_a.gpu_pages, Some(32));
    assert_eq!(sp_a.kappa, 3);
    assert!(!sp_a.deterministic);
    assert!(!sp_a.transcode_v2b);

    // Check all 7 CLI flag spellings map cleanly in check_models_config_cli_flags.
    let cli_err = check_models_config_cli_flags([
        "--kv-spill-dir",
        "--kv-gpu-pages",
        "--kv-spill-kappa",
        "--spill-deterministic",
        "--no-spill-deterministic",
        "--kv-spill-transcode-v2b",
        "--no-kv-spill-transcode-v2b",
    ]).unwrap_err().to_string();
    for (flag, key) in [
        ("--kv-spill-dir", "kv_spill_dir"),
        ("--kv-gpu-pages", "kv_gpu_pages"),
        ("--kv-spill-kappa", "kv_spill_kappa"),
        ("--spill-deterministic", "spill_deterministic"),
        ("--no-spill-deterministic", "spill_deterministic"),
        ("--kv-spill-transcode-v2b", "kv_spill_transcode_v2b"),
        ("--no-kv-spill-transcode-v2b", "kv_spill_transcode_v2b"),
    ] {
        assert!(cli_err.contains(&format!("{flag} (set \"{key}\"")), "{cli_err}");
    }

    for bad_json in [
        r#"{"models":[{"path":"/tmp/a.gguf","kv_gpu_pages":8}]}"#,
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_gpu_pages":8}]}"#,
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","kv_gpu_pages":0}]}"#,
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","kv_spill_kappa":0}]}"#,
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","kv_spill_dir":""}]}"#,
        // Orphan modifiers without kv_spill_dir or kv_gpu_pages must fail closed.
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","kv_spill_kappa":4}]}"#,
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","spill_deterministic":false}]}"#,
        r#"{"models":[{"path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","kv_spill_transcode_v2b":false}]}"#,
        // Explicit duplicate kv_spill_dir across sibling models must fail closed pre-load.
        r#"{"models":[{"alias":"a","path":"/tmp/a.gguf","paged_kv":true,"kv_quant":"tq4","kv_spill_dir":"/tmp/dup"},{"alias":"b","path":"/tmp/b.gguf","paged_kv":true,"kv_quant":"tq4","kv_spill_dir":"/tmp/dup"}]}"#,
    ] {
        assert!(parse_router_config_json(bad_json).is_err(), "expected invalid router config: {bad_json}");
    }
}

#[test]
fn spill_router_cli_rejects_an_implicit_alias_collision_and_spill_overrides() {
    let config = super::TmpPath::new("spill-alias-collision", "models.json");
    std::fs::write(
        &config,
        r#"{
            "defaults":{"paged_kv":true,"kv_quant":"tq4","kv_spill_dir":"slabs","kv_gpu_pages":2},
            "models":[{"path":"first.gguf","alias":"repeat"},{"path":"repeat-00001-of-00002.gguf"}]
        }"#,
    )
    .unwrap();
    let config_path = config.to_str().unwrap();
    let (code, _, err) = run_code(&["serve", "--models-config", config_path]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("duplicate model alias \"repeat\""), "{err}");

    // Use a valid sibling configuration so alias validation cannot mask flag rejection.
    std::fs::write(
        &config,
        r#"{
            "defaults":{"paged_kv":true,"kv_quant":"tq4","kv_gpu_pages":2},
            "models":[{"path":"first.gguf"},{"path":"second.gguf"}]
        }"#,
    )
    .unwrap();
    for (flag, spelling, key) in [
        ("--kv-spill-dir", "--kv-spill-dir=slabs", "kv_spill_dir"),
        ("--kv-gpu-pages", "--kv-gpu-pages=2", "kv_gpu_pages"),
        ("--kv-spill-kappa", "--kv-spill-kappa=3", "kv_spill_kappa"),
        (
            "--spill-deterministic",
            "--spill-deterministic",
            "spill_deterministic",
        ),
        (
            "--no-spill-deterministic",
            "--no-spill-deterministic",
            "spill_deterministic",
        ),
        (
            "--kv-spill-transcode-v2b",
            "--kv-spill-transcode-v2b",
            "kv_spill_transcode_v2b",
        ),
        (
            "--no-kv-spill-transcode-v2b",
            "--no-kv-spill-transcode-v2b",
            "kv_spill_transcode_v2b",
        ),
    ] {
        let (code, _, err) = run_code(&["serve", "--models-config", config_path, spelling]);
        assert_eq!(code, Some(2), "{spelling}: {err}");
        assert!(
            err.contains(&format!(r#"refusing {flag} (set "{key}""#)),
            "{spelling}: {err}"
        );
    }
}

#[test]
fn spill_kappa_above_gpu_pages_is_a_prefetch_budget() {
    use rustymetal::kvcache::lru_dual::{DualLruConfig, LayerDualLru, PagePinTable};
    use rustymetal::serve::config::parse_router_config_json;

    let missing = super::TmpPath::new("spill-kappa-budget", "missing.gguf");
    let (code, _, err) = run_code(&[
        "serve",
        "--port",
        "0",
        "--paged-kv",
        "--fast",
        "--kv-quant",
        "tq4",
        "--kv-gpu-pages=2",
        "--kv-spill-kappa=3",
        missing.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains(missing.to_str().unwrap()), "{err}");

    let router = parse_router_config_json(
        r#"{"models":[{"path":"model.gguf","paged_kv":true,"kv_quant":"tq4","kv_gpu_pages":2,"kv_spill_kappa":3}]}"#,
    )
    .unwrap();
    let spill = &router.models[0].serve.persist.kv_spill;
    assert_eq!((spill.gpu_pages, spill.kappa), (Some(2), 3));
    let mut lru = LayerDualLru::new(
        0,
        DualLruConfig {
            gpu_pages: spill.gpu_pages.unwrap(),
            kappa: spill.kappa,
            ..DualLruConfig::default()
        },
        PagePinTable::default(),
    );
    let pages = [10, 11, 12, 13, 14];
    let decision = lru.decision_from_gpu(&pages, 1, &[0], &[1, 2, 3, 4]).unwrap();
    assert_eq!(decision.cold_faults, [10]);
    assert_eq!(decision.deferred_prefetch, [14]);
    assert_eq!(
        lru.commit_step_barrier(&pages, &decision, &[10, 14]),
        Vec::<u32>::new()
    );
    assert_eq!(lru.resident_pages(), [10, 14]);
    let step2 = lru.decision_from_gpu(&pages, 1, &[0], &[1, 2, 3]).unwrap();
    assert!(step2.cold_faults.is_empty());
    assert_eq!(step2.deferred_prefetch, [13, 12]);
    assert_eq!(
        lru.commit_step_barrier(&pages, &step2, &[13, 12]),
        [14, 10]
    );
    assert_eq!(lru.resident_pages(), [12, 13]);
}

#[cfg(unix)]
#[test]
fn spill_dir_cli_passes_paths_to_the_runtime() {
    use std::fs;
    use std::os::unix::fs::symlink;

    let root = super::TmpPath::dir("spill-cli-paths", "root");
    let real_dir = root.join("real");
    fs::create_dir(&real_dir).unwrap();
    let file = root.join("ordinary-file");
    fs::write(&file, b"unchanged").unwrap();
    let link = root.join("spill-dir-link");
    symlink(&real_dir, &link).unwrap();
    let missing = root.join("missing.gguf");
    for spill_path in [link, file.join("slabs")] {
        let (code, _, err) = run_code(&[
            "serve",
            "--port",
            "0",
            "--paged-kv",
            "--fast",
            "--kv-quant",
            "tq4",
            "--kv-spill-dir",
            spill_path.to_str().unwrap(),
            missing.to_str().unwrap(),
        ]);
        assert_eq!(code, Some(1), "{spill_path:?}: {err}");
        assert!(
            err.contains(missing.to_str().unwrap()),
            "{spill_path:?}: {err}"
        );
    }
    assert_eq!(fs::read_dir(real_dir).unwrap().count(), 0);
    assert_eq!(fs::read(file).unwrap(), b"unchanged");
}

#[test]
fn paged_flash_refuses_head_dim_over_512() {
    let tmp = crate::TmpPath::dir("paged-flash-d576", "m");
    crate::write_tiny_model(&tmp);
    let mut model = rustymetal::nn::LlamaModel::load(&tmp, rustymetal::Device::Cpu).unwrap();
    let cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    let kv = KvCacheConfig::default();

    model.attn_impl = rustymetal::AttnImpl::Flash;
    validate_paged_kv_model(&model, &cfg, &kv).unwrap();

    model.config.head_dim = 576;
    let err = validate_paged_kv_model(&model, &cfg, &kv).unwrap_err();
    assert_eq!(
        err,
        rustymetal::Error::Unsupported("paged_kv: --attn flash requires head_dim <= 512 (got 576)".into())
    );
}

#[test]
fn cli_serve_muse_paged_kv_refusals_auto_and_budget() {
    use rustymetal::gguf::{ArrayValue, GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};

    let dir = crate::TmpPath::dir("paged-muse-cli", "cases");
    let write_hdr = |name: &str, md: &[(String, Value)], with_emb: bool| -> String {
        let p = dir.join(name);
        let specs = if with_emb {
            vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![32, 64] }]
        } else {
            vec![]
        };
        let mut w = GgufWriter::new(std::fs::File::create(&p).unwrap(), md, specs).unwrap();
        if with_emb {
            w.write_tensor(&vec![0u8; 32 * 64 * 2]).unwrap();
        }
        w.finish().unwrap();
        p.to_str().unwrap().to_string()
    };

    let base_md = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        ("muse-glimmer.block_count".into(), Value::U32(4)),
        ("muse-glimmer.embedding_length".into(), Value::U32(32)),
        ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
        ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
        ("muse-glimmer.attention.key_length".into(), Value::U32(16)),
        ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)),
    ];
    let p_ok = write_hdr("muse_ok.gguf", &base_md, true);

    let mut dyn_md = base_md.clone();
    dyn_md.push(("muse-glimmer.rope.scaling.type".into(), Value::String("dynamic".into())));
    let p_dyn = write_hdr("muse_dyn.gguf", &dyn_md, false);

    let mut allswa_md = base_md.clone();
    allswa_md.pop();
    allswa_md.push((
        "muse-glimmer.attention.sliding_window_pattern".into(),
        Value::Array(ArrayValue::Bool(vec![true, true, true, true])),
    ));
    let p_allswa = write_hdr("muse_allswa.gguf", &allswa_md, false);

    let mut bad_md = base_md.clone();
    bad_md.pop();
    bad_md.push((
        "muse-glimmer.attention.sliding_window_pattern".into(),
        Value::Array(ArrayValue::Bool(vec![true, false])),
    ));
    let p_bad = write_hdr("muse_bad.gguf", &bad_md, false);

    let want_dense = "--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only";
    let want_dyn = "--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4";
    let want_allswa = "--paged-kv: Muse-Glimmer requires at least one global NoPE layer";

    for (args, want) in [
        (vec!["serve", "--paged-kv", "--kv-quant", "tq4", p_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--kv-quant", "q8", p_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", "--kv-sparse-top-k", "8", p_ok.as_str()], want_dense),
        (vec!["serve", "--paged-kv", p_dyn.as_str()], want_dyn),
        (vec!["serve", "--paged-kv", p_allswa.as_str()], want_allswa),
        (vec!["serve", "--paged-kv", p_bad.as_str()], "Muse-Glimmer paged KV geometry: "),
    ] {
        let (code, _, stderr) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}, stderr={stderr}");
        assert!(stderr.trim().starts_with(want), "{args:?}: want prefix {want:?}, got {stderr:?}");
    }

    // `--kv-quant auto` resolves to dense on Muse-Glimmer (passes pre-load CLI validation -> exit 1 at load).
    let (code, _, stderr) = run_code(&["serve", "--port", "0", "--paged-kv", "--kv-quant", "auto", p_ok.as_str()]);
    assert_eq!(code, Some(1), "--kv-quant auto should pass CLI validation and fail at weight load: {stderr}");
    assert!(!stderr.contains("supports dense unquantised global KV only"), "{stderr}");

    // Standalone pre-weight admission budget exceeded -> exit 2 with pinned format.
    let (code, _, stderr) = run_code(&[
        "serve", "--paged-kv", "--ctx-size", "65536", "--slots", "4", "--mem-budget", "1M", p_ok.as_str(),
    ]);
    assert_eq!(code, Some(2), "pre-weight budget check must exit 2: {stderr}");
    assert!(
        stderr.trim().starts_with("--paged-kv: working set requires ")
            && stderr.contains(" bytes, exceeding admission budget "),
        "unexpected budget stderr: {stderr:?}"
    );
}
