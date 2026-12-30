use crate::gguf_writer::{Md, T, TmpPath, build, build_sparse, tmp};
use rustymetal::gguf::{GgmlType, GgufHeaderPlan};
use rustymetal::json;
use rustymetal::offload::OffloadOptions;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(args)
        .output()
        .unwrap()
}

fn check_refusal(output: Output, diagnostic: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.lines().any(|line| line == diagnostic), "{stderr}");
}

fn table(name: &str, ty: GgmlType, bytes: usize) -> T {
    T {
        name: name.into(),
        ty,
        dims: vec![256, 16],
        data: vec![0; bytes],
    }
}

pub(super) fn write_header_only(
    path: &Path,
    general_name: &str,
    head: bool,
    alias: bool,
    ty: GgmlType,
) {
    let meta = [
        ("general.architecture", Md::Str("qwen3".into())),
        ("general.name", Md::Str(general_name.into())),
    ];
    let bytes = if alias { 0 } else { 8192 };
    let mut tensors = vec![table("token_embd.weight", ty, bytes)];
    if head {
        tensors.push(table("output.weight", GgmlType::BF16, bytes));
    }
    let (header, _) = build_sparse(&meta, &tensors, 32, 0);
    fs::write(path, header).unwrap();
}

#[test]
fn offload_embed_cli_refuses_before_weight_io() {
    let nonexistent = tmp("missing.gguf");
    let missing = nonexistent.to_str().unwrap();
    for (extra, diagnostic) in [
        (
            vec!["--no-mmap"],
            "--offload-embed cannot be combined with --no-mmap",
        ),
        (
            vec!["--cpu"],
            "--offload-embed cannot be combined with --cpu",
        ),
        (
            vec!["--offload", "none"],
            "--offload-embed cannot be combined with --offload none",
        ),
        (
            vec!["--fuse-adapter", "absent"],
            "--offload-embed cannot be combined with --fuse-adapter",
        ),
    ] {
        for (cmd, tail) in [
            ("generate", vec![missing, "x", "1"]),
            ("serve", vec![missing]),
        ] {
            let mut args = vec![cmd, "--offload-embed"];
            args.extend(extra.iter().copied());
            args.extend(tail);
            check_refusal(cli(&args), diagnostic);
        }
    }
    let suffix = tmp("model.safetensors");
    check_refusal(
        cli(&["serve", "--offload-embed", suffix.to_str().unwrap()]),
        "--offload-embed requires a GGUF decoder model",
    );
    let cases = [
        (
            "tied.gguf",
            false,
            false,
            GgmlType::BF16,
            "--offload-embed requires untied GGUF embeddings (separate output.weight)",
        ),
        (
            "alias.gguf",
            true,
            true,
            GgmlType::BF16,
            "--offload-embed requires untied GGUF embeddings (separate output.weight)",
        ),
        (
            "fp8.gguf",
            true,
            false,
            GgmlType::F8_E4M3,
            "--offload-embed is unavailable for this model or embedding type",
        ),
    ];
    for (file, output, aliases, ty, diagnostic) in cases {
        let path = tmp(file);
        write_header_only(&path, "fixture", output, aliases, ty);
        check_refusal(
            cli(&["serve", "--offload-embed", path.to_str().unwrap()]),
            diagnostic,
        );
        check_refusal(
            cli(&[
                "generate",
                "--offload-embed",
                path.to_str().unwrap(),
                "x",
                "1",
            ]),
            diagnostic,
        );
    }
    let eligible = tmp("eligible-truncated.gguf");
    write_header_only(&eligible, "fixture", true, false, GgmlType::BF16);
    let mappings = rustymetal::weight_file_mappings_created();
    let opts = OffloadOptions {
        offload_embed: true,
        ..Default::default()
    };
    assert!(
        matches!(GgufHeaderPlan::read(&eligible, &opts), Err(rustymetal::Error::Format(s))
        if s.contains("outside the data section"))
    );
    assert_eq!(rustymetal::weight_file_mappings_created(), mappings);
}

#[test]
fn offload_embed_models_config_and_daemon_parity() {
    let parsed = rustymetal::serve::config::parse_router_config_json(
        r#"{"defaults":{"offload_embed":true,"mem_budget":"5M"},"models":[
            {"path":"force.gguf","exact":true},{"path":"auto.gguf","offload_embed":false,"mem_budget":8388609}]}"#,
    ).unwrap();
    assert!(parsed.models[0].offload.offload_embed);
    assert!(!parsed.models[1].offload.offload_embed);
    assert_eq!(parsed.models[0].offload.mem_budget_mib, Some(5));
    assert_eq!(parsed.models[1].offload.mem_budget_mib, Some(8));
    for (flag, field) in [
        ("--offload-embed", "offload_embed"),
        ("--mem-budget", "mem_budget"),
        ("--mem-budget-mib", "mem_budget"),
    ] {
        let err = rustymetal::serve::config::check_models_config_cli_flags([flag])
            .unwrap_err()
            .to_string();
        assert!(
            err.ends_with(&format!(
                "{flag} (set \"{field}\" in the file, per model or under \"defaults\")"
            )),
            "{err}"
        );
    }
    check_refusal(
        cli(&["serve", "-m", "a=missing.gguf", "--offload-embed"]),
        "--offload-embed is not supported with -m ALIAS=PATH or several -m models (offload needs a single model)",
    );
    let td = TmpPath::dir("offload-daemon-dry", "workspace");
    let file = td.join("bad.gguf");
    fs::write(&file, b"corrupt GGUF").unwrap();
    for budget in [["--mem-budget", "5M"], ["--mem-budget-mib", "5"]] {
        let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args([
                "daemon",
                "start",
                "--dry-run",
                "--json",
                file.to_str().unwrap(),
                "--",
                "--offload-embed",
                "--exact",
            ])
            .args(budget)
            .env("XDG_CONFIG_HOME", td.join("config"))
            .env("XDG_STATE_HOME", td.join("state"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let got = json::parse_bytes(&output.stdout).unwrap();
        assert_eq!(got.get("model").and_then(json::Json::as_str), file.to_str());
        assert!(!td.join("state").exists());
    }
    let split = TmpPath::dir("embed-alias-cross-shard", "weights");
    let first = split.join("model-00001-of-00002.gguf");
    let last = split.join("model-00002-of-00002.gguf");
    let meta = [
        ("general.architecture", Md::Str("qwen3".into())),
        ("split.no", Md::U32(0)),
        ("split.count", Md::U32(2)),
    ];
    fs::write(
        &first,
        build(
            &meta,
            &[table("token_embd.weight", GgmlType::BF16, 8192)],
            32,
        ),
    )
    .unwrap();
    fs::write(
        &last,
        build(
            &[("split.no", Md::U32(1)), ("split.count", Md::U32(2))],
            &[table("output.weight", GgmlType::BF16, 8192)],
            32,
        ),
    )
    .unwrap();
    let force = OffloadOptions {
        offload_embed: true,
        ..Default::default()
    };
    assert!(
        GgufHeaderPlan::read(&first, &force)
            .unwrap()
            .untied_embed_bytes()
            > 0
    );
}

#[test]
fn router_host_embed_refuses_before_binding() {
    let td = TmpPath::dir("router-host-embed-refusal", "models");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let path = td.join("models.json");
    let tied = td.join("tied.gguf");
    let alias = td.join("alias.gguf");
    let fp8 = td.join("fp8.gguf");
    write_header_only(&tied, "tied", false, false, GgmlType::BF16);
    write_header_only(&alias, "alias", true, true, GgmlType::BF16);
    write_header_only(&fp8, "fp8", true, false, GgmlType::F8_E4M3);
    for (model, diagnostic) in [
        (tied, "--offload-embed requires untied GGUF embeddings (separate output.weight)"),
        (alias, "--offload-embed requires untied GGUF embeddings (separate output.weight)"),
        (fp8, "--offload-embed is unavailable for this model or embedding type"),
        (td.join("model.safetensors"), "--offload-embed requires a GGUF decoder model"),
    ] {
        fs::write(&path, format!(
            r#"{{"models":[{{"path":{},"offload_embed":true,"preload":true}}]}}"#,
            json::Json::String(model.display().to_string()).to_json(),
        )).unwrap();
        check_refusal(cli(&["serve", "--models-config", path.to_str().unwrap(), "--host", "127.0.0.1", "--port", &port]), diagnostic);
    }
}

#[test]
fn models_config_refuses_host_embed_with_fuse_and_disabled_mtp_modifiers() {
    for (config, expected) in [
        (r#"{"models":[{"path":"absent.gguf","offload_embed":true,"fuse_adapter":"also-absent"}]}"#,
            "--offload-embed cannot be combined with --fuse-adapter"),
        (r#"{"models":[{"path":"absent.gguf","mtp_draft_k":0,"mtp_draft_p_min":0.1}]}"#,
            "--mtp-p-min requires --mtp K > 0"),
        (r#"{"defaults":{"mtp_draft_p_min":0.1},"models":[{"path":"absent.gguf","mtp_draft_k":0}]}"#,
            "--mtp-p-min requires --mtp K > 0"),
    ] {
        assert!(matches!(rustymetal::serve::config::parse_router_config_json(config), Err(rustymetal::Error::InvalidArgument(msg)) if msg == expected));
    }
}
