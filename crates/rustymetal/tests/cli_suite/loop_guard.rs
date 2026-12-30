use super::{MISSING, TmpPath, run_code};
use rustymetal::serve::loop_guard::EffortLevel;
use rustymetal::serve::{ServeConfig, parse_router_config_json};

const UNKNOWN: &str = "--effort-default: unknown effort level \"bogus\" (expected one of: none|off|minimal|low|medium|high|max)";
const ENCODER: &str = "--loop-guard does not apply to a bidirectional encoder model";
const EMBEDDINGS: &str = "--loop-guard cannot be combined with --embeddings";

fn refuses(args: &[&str], expected: &str) {
    let (status, _, stderr) = run_code(args);
    assert_eq!((status, stderr.trim()), (Some(2), expected), "{args:?}");
}

fn encoder_fixture() -> TmpPath {
    let dir = TmpPath::dir("loop_guard_encoder", "model");
    std::fs::write(dir.join("config.json"), r#"{"model_type":"bert"}"#).unwrap();
    dir
}

#[test]
fn cli_matrix_serve_loop_guard() {
    let (status, help, _) = run_code(&["serve", "--help"]);
    assert_eq!(status, Some(0));
    for flag in ["--loop-guard", "--loop-guard-close-ratio RATIO", "--effort-elasticity", "--effort-default LEVEL"] {
        assert!(help.split("advanced reasoning options:").nth(1).unwrap().contains(flag));
    }
    assert!(ServeConfig::default().loop_guard.is_none());
    for (args, expected) in [
        (&["--loop-guard-close-ratio", "0.85"][..], "--loop-guard-close-ratio requires --loop-guard"),
        (&["--effort-elasticity"][..], "--effort-elasticity requires --loop-guard"),
        (&["--loop-guard", "--effort-default=low"][..], "--effort-default requires --effort-elasticity"),
        (&["--loop-guard", "--loop-guard-close-ratio=NaN"][..], "--loop-guard-close-ratio must be finite and in [0.50, 0.95]"),
        (&["--loop-guard", "--effort-elasticity", "--effort-default", "bogus"][..], UNKNOWN),
        (&["--loop-guard", "--embeddings"][..], EMBEDDINGS),
    ] {
        let mut argv = vec!["serve"];
        argv.extend_from_slice(args);
        argv.push(MISSING);
        refuses(&argv, expected);
    }
    let dir = encoder_fixture();
    let path = dir.to_str().unwrap();
    refuses(&["serve", "--loop-guard", path], ENCODER);
    let encoder = format!("encoder={path}");
    refuses(&["serve", "--loop-guard", "-m", "test=/nonexistent/model.gguf", "-m", &encoder], ENCODER);

    let (status, _, err) = run_code(&[
        "serve", "--port", "0", "--paged-kv", "--loop-guard", "--loop-guard-close-ratio", "0.50",
        "--effort-elasticity", "--effort-default=HIGH", MISSING,
    ]);
    assert_eq!(status, Some(1), "expected to reach model loading: {err}");
    assert!(err.contains(MISSING), "{err}");
}

#[test]
fn cli_matrix_serve_loop_guard_router() {
    let dir = TmpPath::dir("loop_guard_models", "router");
    let file = dir.join("models.json");
    let path = file.to_str().unwrap();
    for (flag, key) in [
        ("--loop-guard", "loop_guard"),
        ("--loop-guard-close-ratio=0.5", "loop_guard_close_ratio"),
        ("--effort-elasticity", "effort_elasticity"),
        ("--effort-default=low", "effort_default"),
    ] {
        let flag_name = flag.split('=').next().unwrap();
        let expected = format!(
            "with --models-config only --host, --port, --api-key, --metrics, --memory-budget, --prefill-time-budget-ms, --prefetch and --no-mmap apply on the command line; refusing {flag_name} (set \"{key}\" in the file, per model or under \"defaults\")"
        );
        refuses(&["serve", "--models-config", path, flag], &expected);
        std::fs::write(&file, format!(r#"{{"{key}":null,"models":[{{"path":"unused"}}]}}"#)).unwrap();
        refuses(&["serve", "--models-config", path], &format!(
            "\"{key}\" is a model field: set it under \"defaults\" or on a model"
        ));
    }
    for (fields, diagnostic) in [
        (r#""loop_guard_close_ratio":0.5"#, r#""loop_guard_close_ratio" requires "loop_guard""#),
        (r#""effort_elasticity":true"#, r#""effort_elasticity" requires "loop_guard""#),
        (r#""effort_default":"low""#, r#""effort_default" requires "effort_elasticity""#),
        (r#""loop_guard":true,"loop_guard_close_ratio":0.96"#, "--loop-guard-close-ratio must be finite and in [0.50, 0.95]"),
        (r#""loop_guard":true,"loop_guard_close_ratio":1e999"#, "--loop-guard-close-ratio must be finite and in [0.50, 0.95]"),
        (r#""loop_guard":true,"effort_elasticity":true,"effort_default":"bogus""#, UNKNOWN),
        (r#""loop_guard":true,"embeddings":true"#, EMBEDDINGS),
        (r#""loop_guard":"true""#, r#""loop_guard" must be a boolean"#),
        (r#""loop_guard_close_ratio":null"#, r#""loop_guard_close_ratio" must be a number"#),
        (r#""effort_elasticity":1"#, r#""effort_elasticity" must be a boolean"#),
        (r#""effort_default":false"#, r#""effort_default" must be a string or null"#),
    ] {
        for (json, scope) in [
            (format!(r#"{{"defaults":{{{fields}}},"models":[{{"path":"unused"}}]}}"#), "defaults"),
            (format!(r#"{{"models":[{{"path":"unused",{fields}}}]}}"#), "models[0]"),
        ] {
            std::fs::write(&file, json).unwrap();
            refuses(&["serve", "--models-config", path], &format!("{scope}: {diagnostic}"));
        }
    }
    let fixture = encoder_fixture();
    let encoder = format!("encoder={}", fixture.display());
    let base = format!("base={MISSING}");
    let (status, stdout, stderr) = run_code(&["serve", "-m", &base, "--loop-guard", &encoder]);
    assert_eq!((status, stdout.as_str(), stderr.trim()), (Some(2), "", ENCODER));
    std::fs::write(&file, format!(r#"{{"models":[{{"path":{},"loop_guard":true}}]}}"#,
        rustymetal::json::json_quote(fixture.to_str().unwrap()))).unwrap();
    refuses(&["serve", "--models-config", path], &format!("models[0]: {ENCODER}"));

    let loaded = parse_router_config_json(r#"{
      "defaults":{"loop_guard":true,"loop_guard_close_ratio":0.50,"effort_elasticity":true,"effort_default":"LOW"},
      "models":[
        {"path":"inherit"},
        {"path":"override","loop_guard_close_ratio":0.95,"effort_default":"high"},
        {"path":"clear-guard","loop_guard":false},
        {"path":"clear-elasticity","effort_elasticity":false},
        {"path":"clear-default","effort_default":null}
      ]
    }"#).unwrap();
    let effective: Vec<_> = loaded.models.iter().map(|m| m.serve.loop_guard.as_ref()
        .map(|g| (g.close_ratio, g.effort_elasticity, g.default_effort))).collect();
    assert_eq!(effective, [
        Some((0.50, true, Some(EffortLevel::Low))),
        Some((0.95, true, Some(EffortLevel::High))),
        None,
        Some((0.50, false, None)),
        Some((0.50, true, None)),
    ]);
    let merged = parse_router_config_json(r#"{
      "defaults":{"embeddings":true,"loop_guard_close_ratio":0.50,"effort_default":"max"},
      "models":[{"path":"enabled","embeddings":false,"loop_guard":true,"effort_elasticity":true},
                {"path":"disabled","loop_guard":false}]
    }"#).unwrap();
    let enabled = merged.models[0].serve.loop_guard.as_ref().unwrap();
    assert_eq!((enabled.close_ratio, enabled.default_effort), (0.50, Some(EffortLevel::Max)));
    assert!(merged.models[1].serve.loop_guard.is_none());
    std::fs::write(&file, r#"{"defaults":{"loop_guard":true,"effort_elasticity":true,"effort_default":"low"},
      "models":[{"path":"unused","effort_elasticity":false,"effort_default":"high"}]}"#).unwrap();
    refuses(&["serve", "--models-config", path], r#"models[0]: "effort_default" requires "effort_elasticity""#);
}

#[test]
fn cli_matrix_daemon_loop_guard_passthrough() {
    for sub in ["start", "restart"] {
        for (args, diagnostic) in [
            (&["--loop-guard-close-ratio", "0.5"][..], "--loop-guard-close-ratio requires --loop-guard"),
            (&["--effort-elasticity"][..], "--effort-elasticity requires --loop-guard"),
            (&["--loop-guard", "--effort-default=low"][..], "--effort-default requires --effort-elasticity"),
            (&["--loop-guard", "--loop-guard-close-ratio=inf"][..], "--loop-guard-close-ratio must be finite and in [0.50, 0.95]"),
            (&["--loop-guard", "--effort-elasticity", "--effort-default=bogus"][..], UNKNOWN),
            (&["--loop-guard", "--embedding"][..], EMBEDDINGS),
            (&["--loop-guard", "--alias", "x"][..], "daemon: REFUSED: pass '--alias' before '--' so bind policy and state stay enforced"),
            (&["--loop-guard", "--models-config=file"][..], "daemon: REFUSED: --models-config is not supported in single-model daemon mode"),
            (&["--loop-guard", "--api-key="][..], "daemon: REFUSED: do not pass --api-key after '--' (kept off argv)"),
        ] {
            let mut argv = vec!["daemon", sub, MISSING, "--dry-run", "--"];
            argv.extend_from_slice(args);
            refuses(&argv, diagnostic);
        }
    }
    for args in [
        &["--chat-template", "--loop-guard", "--effort-elasticity"][..],
        &["--chat-template=--loop-guard", "--effort-elasticity"][..],
        &["--chat-template", "--", "--effort-elasticity"][..],
    ] {
        let mut argv = vec!["daemon", "restart", MISSING, "--dry-run", "--"];
        argv.extend_from_slice(args);
        let (status, plan, err) = run_code(&argv);
        assert_eq!((status, plan.as_str(), err.trim()), (Some(2), "", "--effort-elasticity requires --loop-guard"));
    }
    for args in [
        &["--chat-template", "--embedding", "--loop-guard"][..],
        &["--chat-template=--embedding", "--loop-guard", "--"][..],
    ] {
        let mut argv = vec!["daemon", "restart", MISSING, "--dry-run", "--"];
        argv.extend_from_slice(args);
        let (status, _, err) = run_code(&argv);
        assert_eq!(status, Some(0), "{err}");
    }
    let dir = encoder_fixture();
    let (status, plan, err) = run_code(&["daemon", "start", dir.to_str().unwrap(), "--dry-run", "--", "--loop-guard"]);
    assert_eq!(status, Some(0), "{err}");
    assert!(plan.contains("--loop-guard"));
    refuses(&["daemon", "start", dir.to_str().unwrap(), "--", "--loop-guard"], ENCODER);
    let (status, plan, err) = run_code(&[
        "daemon", "start", MISSING, "--dry-run", "--json", "--", "--loop-guard",
        "--loop-guard-close-ratio", "0.95", "--effort-elasticity", "--effort-default=low",
    ]);
    assert_eq!(status, Some(0), "{err}");
    for arg in ["--loop-guard", "--loop-guard-close-ratio", "0.95", "--effort-elasticity", "--effort-default=low"] {
        assert!(plan.contains(&format!("\"{arg}\"")), "{plan}");
    }
}
