use crate::{TmpPath, run_code, write_tiny_model};
use rustymetal::json::{self, Json};
use std::fs;
use std::os::unix::{fs::symlink, net::UnixListener};
use std::process::Command;

#[test]
fn serve_models_config_refuses_cpu_with_explicit_fast_mode() {
    let cfg = TmpPath::new("router-execution", "models.json");
    for (defaults, model) in [
        ("{}", r#","cpu":true,"exact":false"#),
        (r#"{"cpu":true}"#, r#","exact":false"#),
        (r#"{"exact":false}"#, r#","cpu":true"#),
        (r#"{"cpu":true,"exact":false}"#, ""),
    ] {
        fs::write(&cfg, format!(r#"{{"defaults":{defaults},"models":[{{"path":"demo.gguf"{model}}}]}}"#)).unwrap();
        let (code, stdout, stderr) = run_code(&["serve", "--models-config", cfg.to_str().unwrap()]);
        assert_eq!(code, Some(2), "{defaults} / {model}: {stderr}");
        assert!(stdout.is_empty(), "{stdout}");
        assert_eq!(
            stderr.trim_end(),
            "cpu execution requires exact mode (cannot combine cpu: true with exact: false)",
        );
    }
}

#[test]
fn tune_recalibrate_refuses_bypass_and_preserves_exact_refusal() {
    let recalibrate = "--recalibrate";
    let conflict = "tune: --recalibrate cannot be combined with --no-tune-profile/--no-autotune";
    let exact = "tune: cannot tune under --exact, --t2, or --cpu (Tier T2 schedule is fixed)";
    let legacy = "tune: --recalibrate cannot be combined with legacy hill-climber options";
    for bypass in ["--no-tune-profile", "--no-autotune"] {
        for (args, diagnostic) in [
            (vec!["tune", recalibrate, bypass], conflict),
            (vec!["tune", bypass, recalibrate], conflict),
            (vec!["tune", bypass, recalibrate, "--dry-run"], conflict),
            (vec!["tune", recalibrate, bypass, "--exact"], exact),
            (vec!["tune", recalibrate, bypass, "--t2"], exact),
            (vec!["tune", recalibrate, bypass, "--cpu"], exact),
        ] {
            let (code, stdout, stderr) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {stderr}");
            assert!(stdout.is_empty(), "{args:?}: {stdout}");
            assert_eq!(stderr.trim_end(), diagnostic, "{args:?}");
        }
    }
    let (code, stdout, stderr) = run_code(&["tune", recalibrate, "--out", "unused.json"]);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stdout.is_empty(), "{stdout}");
    assert_eq!(stderr.trim_end(), legacy);
}

#[test]
fn tune_bypass_alone_skips_config_and_model_resolution() {
    let root = TmpPath::dir("tune-bypass", "config");
    let config_dir = root.join("rustymetal");
    fs::create_dir(&config_dir).unwrap();
    fs::write(config_dir.join("config.json"), b"invalid JSON").unwrap();
    for bypass in ["--no-tune-profile", "--no-autotune"] {
        let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(["tune", bypass, "--model", crate::MISSING])
            .env("XDG_CONFIG_HOME", &*root)
            .output()
            .unwrap();
        assert!(output.status.success(), "{bypass}: {}", String::from_utf8_lossy(&output.stderr));
        assert!(output.stdout.is_empty() && output.stderr.is_empty(), "{bypass}: {output:?}");
    }
}

#[test]
fn launch_valued_flags_accept_equals_and_cli_port_wins() {
    let root = TmpPath::dir("launch-equals", "root");
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .arg("launch")
            .args(args)
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_STATE_HOME", root.join("state"))
            .env("RUSTYMETAL_PORT", "bad")
            .env_remove("RUSTYMETAL_API_KEY")
            .output()
            .unwrap()
    };
    for (port, model) in [("-p=9090", "-m=demo"), ("--port=9090", "--model=demo")] {
        let output = run(&[
            "claude", "--host=127.0.0.2", port, model, "--api-key=fixture=key",
            "--dry-run", "--json", "--", "--tool-opt=keep",
        ]);
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(!stdout.contains("fixture=key"), "{stdout}");
        let doc = json::parse(&stdout).unwrap();
        let env = doc.get("env").unwrap();
        assert_eq!(env.get("ANTHROPIC_BASE_URL").and_then(Json::as_str), Some("http://127.0.0.2:9090"));
        assert_eq!(env.get("ANTHROPIC_MODEL").and_then(Json::as_str), Some("demo"));
        assert_eq!(env.get("ANTHROPIC_AUTH_TOKEN").and_then(Json::as_str), Some("***"));
        assert_eq!(doc.get("args").and_then(Json::as_array).unwrap(), [Json::String("--tool-opt=keep".into())]);
    }

    let dir = root.join("custom config");
    let output = run(&["opencode", "--port", "9090", &format!("--config-dir={}", dir.display()), "--dry-run", "--json"]);
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let doc = json::parse(&String::from_utf8_lossy(&output.stdout)).unwrap();
    assert_eq!(doc.get("target_path").and_then(Json::as_str), dir.join("opencode.json").to_str());
    assert!(!dir.exists());

    let output = run(&["claude", "--dry-run"]);
    assert_eq!(output.status.code(), Some(1));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr).trim_end(),
        r#"launch: config: invalid RUSTYMETAL_PORT "bad" (expected 1..=65535)"#,
    );
    for invalid in ["--port=0", "-p=bad", "--dry-run=true", "--=extra"] {
        let output = run(&["claude", invalid]);
        assert_eq!(output.status.code(), Some(2), "{invalid}: {output:?}");
        assert!(String::from_utf8_lossy(&output.stderr).starts_with("usage: launch "), "{invalid}: {output:?}");
    }
}

#[test]
fn lora_train_yields_on_files_and_nonempty_directories_only() {
    let root = TmpPath::dir("yield", "r");
    let model = root.join("model");
    write_tiny_model(&model);
    let data = root.join("train.jsonl");
    fs::write(&data, "{\"prompt\":\"ab\",\"response\":\"cd\"}\n").unwrap();

    let fifo = root.join("f");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());
    let socket = root.join("s");
    let _listener = UnixListener::bind(&socket).unwrap();
    let file = root.join("signal");
    fs::write(&file, b"").unwrap();
    let link = root.join("link");
    symlink(&file, &link).unwrap();
    let empty = root.join("empty");
    fs::create_dir(&empty).unwrap();
    let nonempty = root.join("nonempty");
    fs::create_dir(&nonempty).unwrap();
    fs::write(nonempty.join("signal"), b"").unwrap();

    for (index, (path, expected)) in [
        (root.join("missing"), 0), (empty, 0), (fifo, 0), (socket, 0),
        (file, 75), (link, 75), (nonempty, 75),
    ].into_iter().enumerate() {
        let out = root.join(format!("out-{index}"));
        let (code, _, stderr) = run_code(&[
            "lora-train", "--cpu", "--raw", "--skip-preflight", "--steps", "2",
            "--rank", "2", "--alpha", "4", "--data", data.to_str().unwrap(),
            "--yield-on-file", path.to_str().unwrap(), "--min-hold-secs", "0",
            "--out", out.to_str().unwrap(), model.to_str().unwrap(),
        ]);
        assert_eq!(code, Some(expected), "{}: {stderr}", path.display());
        if expected == 75 {
            assert!(stderr.contains(&format!("[yield] step=1/2 yielded cleanly on {}", path.display())), "{stderr}");
        } else {
            assert!(!stderr.contains("[yield]"), "{stderr}");
        }
    }
}
