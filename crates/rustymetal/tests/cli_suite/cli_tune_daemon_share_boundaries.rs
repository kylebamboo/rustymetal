use crate::cli::bench_share::{self, EngineInfo, HardwareInfo, LbSubmission, MetricsInfo, ModelInfo};
use crate::cli::tune::{
    LeverEvaluator, ModelKnobBounds, TuneConfig, closed_lever_candidates,
    profile_io::{
        LedgerEntry, ServeKnobs, TuneProfileEntry, append_ledger_entry, validate_output_paths,
        write_tune_profile_atomic,
    },
    runner::LiveModelEvaluator,
};
use crate::gguf_writer::{self, Md, T};
use crate::{TmpPath, run_code, write_tiny_model};
use rustymetal::T1Thresholds;
use rustymetal::gguf::GgmlType;
use rustymetal::json;
use rustymetal::preflight::autotune::{ServeProfile, TuneProfileKey};
use std::fs;
use std::os::unix::fs::{FileTypeExt, PermissionsExt, symlink};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn isolated_cli(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
    cmd.env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_STATE_HOME", root.join("state"))
        .env_remove("RUSTYMETAL_API_KEY");
    cmd
}

// A regression opening the readerless FIFO must fail this case within a bounded time.
fn run_with_deadline(cmd: &mut Command, timeout: Duration) -> Output {
    let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let deadline = Instant::now() + timeout;
    while child.try_wait().unwrap().is_none() {
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("command timed out: {cmd:?}");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    child.wait_with_output().unwrap()
}

#[test]
fn tune_cli_refuses_unsafe_outputs_before_loading_weights() {
    let root = TmpPath::dir("rmx_cli_boundaries", "tune");
    let model = root.join("header-only.gguf");
    let metadata = [
        ("general.architecture", Md::Str("llama".into())),
        ("llama.block_count", Md::U32(1)),
        ("llama.embedding_length", Md::U32(64)),
        ("llama.attention.head_count", Md::U32(2)),
        ("llama.attention.head_count_kv", Md::U32(1)),
    ];
    let tensor = T {
        name: "token_embd.weight".into(),
        ty: GgmlType::F32,
        dims: vec![1],
        data: 1.0_f32.to_le_bytes().to_vec(),
    };
    fs::write(&model, gguf_writer::build(&metadata, &[tensor], 32)).unwrap();
    let parent = root.join("uncreated").join("nested");
    let out = parent.join("tune_profile.json");
    let ledger = parent.join("ledger.jsonl");
    validate_output_paths(&out, &ledger).unwrap();
    assert!(
        !parent.parent().unwrap().exists(),
        "preflight created output directories"
    );

    let sentinel = root.join("sentinel.json");
    fs::write(&sentinel, b"sentinel").unwrap();
    let link = root.join("profile-link");
    symlink(&sentinel, &link).unwrap();
    let link_dir = root.join("directory-link");
    let directory = root.join("real-directory");
    fs::create_dir(&directory).unwrap();
    symlink(&directory, &link_dir).unwrap();
    let nested = link_dir.join("new").join("tune_profile.json");
    let fifo = root.join("output.fifo");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let invalid_paths = [
        (&link, &ledger, "refusing symlink or non-regular target path"),
        (&out, &directory, "refusing symlink or non-regular target path"),
        (&fifo, &ledger, "refusing symlink or non-regular target path"),
        (&out, &fifo, "refusing symlink or non-regular target path"),
        (&nested, &ledger, "unsafe non-directory or symlink parent"),
    ];
    for (out, ledger, diagnostic) in invalid_paths {
        let result = run_with_deadline(
            isolated_cli(&root)
                .args(["tune", "--model"])
                .arg(&model)
                .arg("--out")
                .arg(out)
                .arg("--ledger")
                .arg(ledger),
            Duration::from_secs(10),
        );
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(1), "{stderr}");
        assert!(stderr.contains(diagnostic), "{stderr}");
        assert!(result.stdout.is_empty());
    }
    assert_eq!(fs::read(&sentinel).unwrap(), b"sentinel");
    assert_eq!(fs::read_link(&link).unwrap(), sentinel);
    assert!(fs::metadata(&fifo).unwrap().file_type().is_fifo());
    assert!(fs::read_dir(&directory).unwrap().next().is_none());
    assert!(!parent.parent().unwrap().exists());

    let result = isolated_cli(&root)
        .args(["tune", "--dry-run", "--model"])
        .arg(&model)
        .arg("--out")
        .arg(&out)
        .arg("--ledger")
        .arg(&ledger)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(String::from_utf8_lossy(&result.stdout).contains("tune (dry-run): arch=llama"));
    assert!(!parent.parent().unwrap().exists());

    let json_res = isolated_cli(&root)
        .args(["tune", "--dry-run", "--json", "--model"])
        .arg(&model)
        .arg("--out")
        .arg(&out)
        .arg("--ledger")
        .arg(&ledger)
        .output()
        .unwrap();
    assert!(json_res.status.success(), "{}", String::from_utf8_lossy(&json_res.stderr));
    use rustymetal::json::Json;
    let parsed = rustymetal::json::parse(&String::from_utf8_lossy(&json_res.stdout)).expect("tune --dry-run --json must emit valid JSON");
    assert_eq!(parsed.get("dry_run").and_then(Json::as_bool), Some(true));
    assert_eq!(parsed.get("arch").and_then(Json::as_str), Some("llama"));
    assert!(parsed.get("candidates").and_then(Json::as_u64).unwrap_or(0) > 0);
    assert_eq!(parsed.get("out").and_then(Json::as_str), Some(out.to_str().unwrap()));
    assert!(!parent.parent().unwrap().exists());
}

#[test]
fn tune_profile_and_ledger_reject_dangling_links_and_preserve_valid_entries() {
    let root = TmpPath::dir("rmx_cli_boundaries", "profile-io");
    let entry = TuneProfileEntry {
        key: TuneProfileKey { topology_key: "llama".into(), ..Default::default() },
        t1_thresholds: T1Thresholds::DEFAULT,
        serve_knobs: ServeKnobs::default(),
        updated_unix_secs: 1,
    };
    let record = LedgerEntry {
        ts_unix_secs: 1,
        key: entry.key.clone(),
        lever: "slots".into(),
        candidate: "2".into(),
        accepted: false,
        gate: Some("fixture".into()),
        detail: "measured rejection".into(),
        message: None,
        primary_ci_lo_a1: None,
        primary_ci_lo_a2: None,
        secondary_ratio_a1: None,
        secondary_ratio_a2: None,
        thermal_state: None,
        power_source: None,
        invalidations: 0,
        command: "rustymetal tune".into(),
    };
    let missing = root.join("absent");
    let link = root.join("dangling-link");
    symlink(&missing, &link).unwrap();
    let expected = format!("tune: refusing symlink or non-regular target path {}", link.display());
    assert_eq!(write_tune_profile_atomic(&link, &entry).unwrap_err(), expected);
    assert_eq!(append_ledger_entry(&link, &record).unwrap_err(), expected);
    assert!(!missing.exists());
    assert_eq!(fs::read_link(&link).unwrap(), missing);

    let out = root.join("private").join("tune_profile.json");
    let ledger = out.with_file_name("ledger.jsonl");
    write_tune_profile_atomic(&out, &entry).unwrap();
    append_ledger_entry(&ledger, &record).unwrap();
    let before = fs::read(&out).unwrap();
    let mut bad = entry.clone();
    bad.t1_thresholds.t1_gemm_min_m = u32::MAX;
    assert!(
        write_tune_profile_atomic(&out, &bad)
            .unwrap_err()
            .contains("outside tested bounds")
    );
    assert_eq!(fs::read(&out).unwrap(), before);
    let mut other = entry.clone();
    other.key.topology_key = "qwen3".into();
    write_tune_profile_atomic(&out, &other).unwrap();
    let mut revised = entry;
    revised.serve_knobs.slots = 1;
    write_tune_profile_atomic(&out, &revised).unwrap();
    let doc = json::parse_bytes(&fs::read(&out).unwrap()).unwrap();
    let entries = doc.get("entries").unwrap().as_array().unwrap();
    assert_eq!(entries, &[other.to_json(), revised.to_json()]);
    assert_eq!(
        fs::read_to_string(&ledger).unwrap(),
        format!("{}\n", record.to_json_line())
    );
    for path in [&out, &ledger] {
        assert_eq!(fs::metadata(path).unwrap().permissions().mode() & 0o777, 0o600);
    }
    assert_eq!(fs::read_dir(out.parent().unwrap()).unwrap().count(), 2);
}

#[test]
fn tune_live_admission_refuses_unwired_levers_and_search_respects_slot_cap() {
    let root = TmpPath::dir("rmx_cli_boundaries", "evaluator");
    write_tiny_model(&root);
    let evaluator = LiveModelEvaluator::load(
        &root, 512, 8, ServeProfile::Auto, Default::default(), &mut TuneConfig::default(), false,
    ).unwrap();
    assert!(
        !evaluator.requires_single_slot(),
        "the dense fixture is the multi-slot control"
    );

    for lever in ["spec_k", "pruned_draft_head"] {
        assert_eq!(
            evaluator.check_lever_wired(lever).unwrap_err(),
            "tune: speculative arms require an inline MTP head",
        );
    }

    let initial = TuneConfig {
        serve: ServeKnobs {
            slots: 1,
            spec_k: 3,
            ..ServeKnobs::default()
        },
        ..TuneConfig::default()
    };
    for (cap, expected_slots) in [(1, &[][..]), (2, &[2][..]), (3, &[2][..]), (4, &[2, 4][..])] {
        let bounds = ModelKnobBounds {
            has_mtp: true,
            has_rmvf_table: true,
            supports_batched_decode: true,
            max_slots: cap,
            ..Default::default()
        };
        let candidates = closed_lever_candidates(&initial, bounds);
        let mut slots = Vec::new();
        let mut unwired = Vec::new();
        for candidate in candidates {
            match candidate.lever {
                "slots" => {
                    evaluator.check_lever_wired("slots").unwrap();
                    assert_eq!(candidate.config.serve.spec_k, 3);
                    slots.push(candidate.config.serve.slots);
                }
                lever @ ("spec_k" | "pruned_draft_head") => {
                    assert_eq!(
                        evaluator.check_lever_wired(lever).unwrap_err(),
                        "tune: speculative arms require an inline MTP head",
                    );
                    unwired.push(lever);
                }
                _ => assert_ne!(candidate.config.serve.kv_quant, "tq4"),
            }
        }
        assert_eq!(slots, expected_slots, "slot cap {cap}");
        assert!(unwired.is_empty());
    }
}

#[test]
fn tune_candidate_space_excludes_gguf_and_tq4_levers_when_unsupported() {
    let current = TuneConfig::default();
    for (is_gguf, tq4_supported) in [(false, false), (false, true), (true, false), (true, true)] {
        let bounds = ModelKnobBounds { is_gguf, tq4_supported, ..Default::default() };
        let candidates = closed_lever_candidates(&current, bounds);
        assert_eq!(candidates.iter().any(|c| c.lever == "t1_gguf_act_mm64_min_rows"), is_gguf);
        assert_eq!(candidates.iter().any(|c| c.lever == "kv_quant" && c.value_label == "tq4"), tq4_supported);
    }
}

#[test]
fn generate_and_tune_reject_flag_traps_before_model_lookup() {
    let missing = crate::MISSING;
    for (args, diagnostic) in [
        (vec!["generate", "-m", missing, "hello", "-bad"], "unknown flag -bad"),
        (
            vec!["generate", "-m", missing, "--model", missing, "hello"],
            "duplicate model: -m/--model specified more than once",
        ),
        (
            vec!["generate", "-m", missing, "hello", "18446744073709551616"],
            "duplicate model or invalid max-tokens",
        ),
        (vec!["generate", "--cpu=1", missing, "hello"], "unknown flag --cpu"),
        (
            vec!["tune", "--dry-run", "--no-tune-profile", "--t2", "-m", missing],
            "tune: cannot tune under --exact, --t2, or --cpu",
        ),
        (
            vec!["tune", "--dry-run", "--ctx=511", "-m", missing],
            "tune: --ctx must be >= 512",
        ),
        (vec!["tune", "--dry-run", "--spec-k=1", "-m", missing], "usage: tune"),
    ] {
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: {stderr}");
        assert!(stderr.contains(diagnostic), "{args:?}: {stderr}");
        assert!(stdout.is_empty(), "{args:?}: {stdout}");
    }
}

#[test]
fn daemon_aliases_refuse_managed_passthrough_and_preserve_dry_run_state() {
    let root = TmpPath::dir("rmx_cli_boundaries", "daemon");
    let state = root.join("state/rustymetal");
    fs::create_dir_all(&state).unwrap();
    let marker = state.join("serve.log");
    fs::write(&marker, b"fixture log").unwrap();
    let model = root.join("unresolved.gguf");
    let models = root.join("models");
    fs::create_dir(&models).unwrap();
    let run = |subcommand: &[&str], extra: &[&str]| {
        isolated_cli(&root)
            .args(subcommand)
            .args(["--dry-run", "--json", "--port=65535", "--slots=1", "--models-dir"])
            .arg(&models)
            .arg(&model)
            .arg("--")
            .args(extra)
            .output()
            .unwrap()
    };
    for (subcommand, extra, expected) in [
        (
            &["up"][..],
            &["--attn=flash", "-p=65534"][..],
            "pass '-p=65534' before '--'",
        ),
        (
            &["daemon", "restart"][..],
            &["-np=auto"][..],
            "pass '-np=auto' before '--'",
        ),
        (
            &["daemon", "up"][..],
            &["--api-key=fixture"][..],
            "do not pass --api-key after '--'",
        ),
        (
            &["daemon", "start"][..],
            &["--models-config", "fixture.json"][..],
            "--models-config is not supported in single-model daemon mode",
        ),
    ] {
        let result = run(subcommand, extra);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert_eq!(result.status.code(), Some(2), "{stderr}");
        assert!(stderr.contains(expected), "{stderr}");
        assert!(result.stdout.is_empty());
    }
    let result = run(&["up"], &["--attn=flash", "--kv-quant=q8"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let plan = json::parse_bytes(&result.stdout).unwrap();
    assert_eq!(plan.get("port").unwrap().as_u64(), Some(65535));
    let args = plan.get("args").unwrap().as_array().unwrap();
    assert_eq!(args[args.len() - 3].as_str(), Some("--attn=flash"));
    assert_eq!(args[args.len() - 2].as_str(), Some("--kv-quant=q8"));
    assert_eq!(args.last().unwrap().as_str(), model.to_str());
    assert_eq!(fs::read(&marker).unwrap(), b"fixture log");
    assert_eq!(fs::read_dir(&state).unwrap().count(), 1);
}

#[test]
fn share_rejects_leading_dash_model_names_and_unsafe_urls_offline() {
    let mut submission = LbSubmission {
        schema_version: bench_share::SCHEMA_VERSION.into(),
        client_ts: 1,
        provenance_tier: bench_share::PROVENANCE_COMMUNITY_CLI.into(),
        hardware: HardwareInfo {
            chip: "Apple M3".into(),
            model_id: "Mac15,14".into(),
            ram_gb: 96,
            macos_version: "15.4".into(),
            gpu_cores: 60,
        },
        engine: EngineInfo {
            rustymetal_version: "0.4.0".into(),
            git_sha: "0".repeat(40),
            exec_mode: "exact".into(),
            kv_quant: "f16".into(),
            spec_mode: "none".into(),
        },
        model: ModelInfo {
            model_name: "qwen3-4b".into(),
            model_family: "qwen3".into(),
            quant: "BF16".into(),
            format: "safetensors".into(),
            file_bytes: 4,
            active_bytes: 4,
        },
        metrics: MetricsInfo {
            decode_tps: 1.0,
            decode_long_tps: None,
            prefill_tps: 1.0,
            ctx_len: 64,
            hot_ttft_ms: None,
            peak_rss_mb: 1.0,
            swap_mb: 0.0,
            llama_cpp_ratio: None,
        },
        eval_suite_version: "eval-v1".into(),
        eval_gates: vec![],
    };
    bench_share::check_submission_pii(&submission).unwrap();
    for name in ["-", "-qwen3", "--qwen3"] {
        submission.model.model_name = name.into();
        assert_eq!(
            bench_share::check_submission_pii(&submission).unwrap_err(),
            "bench: refused to share: field \"model.model_name\" must not start with '-'",
        );
    }

    for url in [
        "--max-time",
        "http://rustymetal.org/",
        "https://rustymetal.org:0443/",
        "https://rustymetal.org:444/",
        "https://rustymetal.org.example.invalid/",
        "https://example.invalid@rustymetal.org/",
        "https://127.0.0.1/",
        "https://[::1]/",
        "https://rustymetal.org/a b",
    ] {
        let err = bench_share::build_share_curl_args(url).unwrap_err();
        assert_eq!(err.exit_code(), 2, "{url:?}");
        assert!(err.message().starts_with("bench: REFUSED: host"), "{url:?}: {err:?}");
    }
    let url = "https://RUSTYMETAL.ORG:443/api/v1/leaderboard?mode=fixture";
    let args = bench_share::build_share_curl_args(url).unwrap();
    assert_eq!(args.first().map(String::as_str), Some("-q"));
    assert_eq!(&args[args.len() - 2..], ["--", url]);
    for pair in [
        ["--max-time", "30"],
        ["--max-filesize", "65536"],
        ["--max-redirs", "0"],
        ["--data-binary", "@-"],
        ["-w", "\n%{http_code}"],
    ] {
        assert!(args.windows(2).any(|window| window == pair), "{pair:?}: {args:?}");
    }
    assert!(
        !args
            .iter()
            .any(|arg| matches!(arg.as_str(), "--fail" | "--location" | "--insecure"))
    );
}

#[test]
fn share_diagnostics_distinguish_http_boundaries_from_transport_failures() {
    for (status, diagnostic) in [
        (403, "leaderboard request was blocked"),
        (413, "payload too large"),
        (429, "leaderboard rate limit reached"),
        (499, "leaderboard rejected submission"),
        (500, "leaderboard server is temporarily unavailable"),
        (599, "leaderboard server is temporarily unavailable"),
        (600, "leaderboard rejected submission"),
    ] {
        let message = bench_share::format_share_http_error(status, " \n sample body\r\n");
        assert!(message.contains(diagnostic), "{message}");
        assert!(message.contains(&format!("HTTP {status}")));
        assert!(message.ends_with("sample body"));
    }
    for (code, detail) in [
        (Some(5), "proxy/firewall"),
        (Some(56), "proxy/firewall"),
        (Some(77), "TLS verification"),
        (Some(63), "curl exit 63"),
        (None, "terminated by signal"),
    ] {
        let message = bench_share::classify_curl_share_error(code, " \t\n");
        assert!(
            message.contains(detail) && message.contains("no diagnostic output from curl"),
            "{message}"
        );
    }
}

#[test]
fn generate_with_additive_lora_skips_cached_inline_mtp_depth() {
    use rustymetal::preflight::autotune::{ModelByteInventory, current_tune_profile_key};
    use rustymetal::{Device, lora::{LoraAdapter, LoraConfig}, nn::LlamaModel};
    let root = TmpPath::dir("rmx_cli_boundaries", "generate-tune");
    let model_path = root.join("model");
    let adapter_path = root.join("adapter");
    write_tiny_model(&model_path);
    let model = LlamaModel::load(&model_path, Device::Cpu).unwrap();
    LoraAdapter::new(&model, LoraConfig::default()).unwrap().save(&adapter_path).unwrap();
    let inventory = ModelByteInventory::from_path(&model_path).unwrap();
    let profile = root.join("cache/rustymetal/tune_profile.json");
    write_tune_profile_atomic(&profile, &TuneProfileEntry {
        key: current_tune_profile_key(&inventory, ServeProfile::Auto),
        t1_thresholds: T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT },
        serve_knobs: ServeKnobs { spec_k: 3, prefill_chunk: 64, ..Default::default() },
        updated_unix_secs: 1,
    }).unwrap();
    for (overrides, notice) in [
        (&[][..], "generate: applied tune_profile.json (t1=custom; serve_knobs: spec_k skipped (adapter or draft model active), prefill_chunk=64, kv_quant=none, attn=exact)"),
        (&["--no-mtp", "--prefill-chunk=128", "--kv-quant=none", "--attn=exact"][..],
            "generate: applied tune_profile.json (t1=custom; serve_knobs: none)"),
        (&["--no-tune-profile"][..], "serve: skipping tune_profile.json (--no-tune-profile); using default static T1"),
    ] {
        let result = isolated_cli(&root)
            .args(["generate", "--raw", "--adapter"]).arg(&adapter_path).args(overrides)
            .arg(&model_path).args(["hi", "1"]).output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{stderr}");
        assert!(stderr.contains(notice), "{stderr}");
    }
}

#[test]
fn explicit_serve_knobs_override_tune_cache_in_each_config_mode() {
    use rustymetal::preflight::autotune::{ModelByteInventory, current_tune_profile_key};

    let root = TmpPath::dir("rmx_cli_boundaries", "serve-tune");
    let model_path = root.join("model");
    write_tiny_model(&model_path);
    let inventory = ModelByteInventory::from_path(&model_path).unwrap();
    write_tune_profile_atomic(&root.join("cache/rustymetal/tune_profile.json"), &TuneProfileEntry {
        key: current_tune_profile_key(&inventory, ServeProfile::Auto),
        t1_thresholds: T1Thresholds { t1_gemm_min_m: 12, t1_moe_mm_min_rows: 8, ..T1Thresholds::DEFAULT },
        serve_knobs: ServeKnobs {
            slots: 4, prefill_chunk: 64, profile: "team".into(), attn: "flash".into(), ..Default::default()
        },
        updated_unix_secs: 1,
    }).unwrap();

    let models = root.join("models.json");
    let model_json = json::Json::String(model_path.display().to_string()).to_json();
    fs::write(&models, format!(r#"{{
        "defaults":{{"ctx_size":256,"slots":2,"attn":"exact"}},
        "models":[{{"path":{model_json},"prefill_chunk":128,"kv_quant":"none"}}]
    }}"#)).unwrap();
    let model = model_path.to_str().unwrap();
    let alias_model = format!("demo={model}");
    let models = models.to_str().unwrap();

    let refused = run_with_deadline(
        isolated_cli(&root)
            .args(["serve", "--models-config", models, "--slots", "2", "--prefill-chunk", "128"]),
        Duration::from_secs(10),
    );
    let stderr = String::from_utf8(refused.stderr).unwrap();
    assert_eq!(refused.status.code(), Some(2), "{stderr}");
    for diagnostic in [r#"--slots (set "slots""#, r#"--prefill-chunk (set "prefill_chunk""#] {
        assert!(stderr.contains(diagnostic), "missing {diagnostic:?} in {stderr}");
    }

    // Each mode protects explicit values while the cache still applies the unpinned profile.
    let pinned = "serve: applied tune_profile.json (arch=qwen3; t1=custom; serve_knobs: profile=team)";
    for (mode, args) in [
        ("single", vec![model, "--ctx-size", "256", "--slots", "2", "--prefill-chunk", "128", "--kv-quant", "none", "--attn", "exact"]),
        ("alias", vec!["-m", &alias_model, "--ctx-size", "256", "--slots", "2", "--prefill-chunk", "128", "--kv-quant", "none", "--attn", "exact"]),
        ("models-config", vec!["--models-config", models]),
        ("unpinned", vec![model, "--ctx-size", "256", "--kv-quant", "none"]),
        ("router-unpinned", vec!["-m", &alias_model, "--ctx-size", "256", "--kv-quant", "none"]),
        ("low-mem", vec![model, "--ctx-size", "256", "--low-mem"]),
    ] {
        let want = match mode {
            "unpinned" | "router-unpinned" => {
                "serve: applied tune_profile.json (arch=qwen3; t1=custom; serve_knobs: slots=4, prefill_chunk=64, profile=team, attn=flash)"
            }
            _ => pinned,
        };
        let log = root.join(format!("{mode}.log"));
        let mut child = isolated_cli(&root).args(["serve", "--host", "127.0.0.1", "--port", "0"])
            .args(args).stdout(Stdio::null()).stderr(fs::File::create(&log).unwrap())
            .spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
            if fs::read_to_string(&log).unwrap().contains("serve: applied tune_profile.json") {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = child.kill();
        child.wait().unwrap();
        let stderr = fs::read_to_string(log).unwrap();
        assert!(stderr.lines().any(|line| line == want), "{mode}: {stderr}");
    }
}

#[test]
fn generate_applies_cached_flash_unless_attention_is_pinned_or_low_mem() {
    use rustymetal::preflight::autotune::{ModelByteInventory, current_tune_profile_key};

    let root = TmpPath::dir("rmx_cli_boundaries", "generate-attn");
    let model_path = root.join("model");
    write_tiny_model(&model_path);
    let inventory = ModelByteInventory::from_path(&model_path).unwrap();
    write_tune_profile_atomic(&root.join("cache/rustymetal/tune_profile.json"), &TuneProfileEntry {
        key: current_tune_profile_key(&inventory, ServeProfile::Auto),
        t1_thresholds: T1Thresholds::DEFAULT,
        serve_knobs: ServeKnobs { attn: "flash".into(), ..Default::default() },
        updated_unix_secs: 1,
    }).unwrap();

    for (flags, knobs) in [
        (&[][..], "attn=flash"),
        (&["--attn", "exact"][..], "none"),
        (&["--low-mem"][..], "none"),
    ] {
        let result = run_with_deadline(
            isolated_cli(&root)
                .args(["generate", "--raw", "--no-mtp", "--prefill-chunk=128", "--kv-quant=none"])
                .args(flags).arg(&model_path).args(["hi", "1"]),
            Duration::from_secs(60),
        );
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(result.status.success(), "{flags:?}: {stderr}");
        let want = format!("generate: applied tune_profile.json (t1=default; serve_knobs: {knobs})");
        assert!(stderr.lines().any(|line| line == want), "{flags:?}: {stderr}");
    }
}
