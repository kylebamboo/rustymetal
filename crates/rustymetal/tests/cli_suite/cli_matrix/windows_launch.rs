#![allow(clippy::unwrap_used, clippy::expect_used)] // test code

use crate::TmpPath;
use rustymetal::json::{self, Json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const EXPECTED_OPENCODE_ERR: &str = "launch opencode: cannot determine config directory (set XDG_CONFIG_HOME, HOME, or USERPROFILE to an absolute path, or pass --config-dir <DIR>)";

fn run_launch_isolated(cwd: &Path, envs: &[(&str, &str)], args: &[&str]) -> (Option<i32>, String, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
    cmd.current_dir(cwd)
        .args(args)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("XDG_STATE_HOME")
        .env_remove("HOME")
        .env_remove("USERPROFILE")
        .env_remove("LOCALAPPDATA")
        .env_remove("RUSTYMETAL_API_KEY")
        .env_remove("RUSTYMETAL_HOST")
        .env_remove("RUSTYMETAL_PORT");
    for &(k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_list_config_paths_null(stdout: &str) {
    let doc = json::parse(stdout).unwrap();
    let tools = doc.get("tools").and_then(Json::as_array).unwrap();
    assert_eq!(tools.len(), 6);
    for tool in tools {
        let id = tool.get("id").and_then(Json::as_str).unwrap();
        if matches!(id, "opencode" | "cline" | "open-webui" | "editor") {
            assert!(
                tool.get("config_dir").is_some_and(Json::is_null),
                "{id}: expected null config_dir, got {tool:?}"
            );
            assert_eq!(
                tool.get("config_dir_exists").and_then(Json::as_bool),
                Some(false),
                "{id}: expected config_dir_exists=false"
            );
        }
    }
}

pub fn run_windows_launch_refuses_implicit_cwd_config() {
    let work = TmpPath::dir("cli_win_launch_cwd", "root");
    let cwd = work.join("cwd");
    let other_cwd = work.join("other-cwd");
    fs::create_dir_all(&cwd).unwrap();
    fs::create_dir_all(&other_cwd).unwrap();

    // Plant synthetic sentinel configs in CWD-relative locations that older code could read/write.
    let sentinels: Vec<(PathBuf, &str)> = vec![
        (cwd.join(".config").join("opencode").join("opencode.json"), "{\"sentinel\":\"cwd-dot\"}\n"),
        (cwd.join("rel-xdg").join("opencode").join("opencode.json"), "{\"sentinel\":\"rel-xdg\"}\n"),
        (cwd.join("rel-home").join(".config").join("opencode").join("opencode.json"), "{\"sentinel\":\"rel-home\"}\n"),
        (cwd.join("rel-prof").join(".config").join("opencode").join("opencode.json"), "{\"sentinel\":\"rel-prof\"}\n"),
    ];
    for (path, body) in &sentinels {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, body).unwrap();
    }
    let assert_sentinels_unchanged = || {
        for (path, body) in &sentinels {
            assert_eq!(
                fs::read_to_string(path).unwrap(),
                *body,
                "sentinel {} was modified",
                path.display()
            );
        }
    };

    // 1. All roots absent: `launch list` reports null config paths, and both dry-run and live
    //    `launch opencode` fail closed before touching CWD sentinels.
    let (code, out, err) = run_launch_isolated(&cwd, &[], &["launch", "list", "--json"]);
    assert_eq!(code, Some(0), "list stderr={err}");
    assert_list_config_paths_null(&out);
    for args in [
        &["launch", "opencode", "--dry-run"][..],
        &["launch", "opencode", "--dry-run", "--json"][..],
        &["launch", "opencode", "--api-key", "sk-secret-never-write"][..],
    ] {
        let (code, out, err) = run_launch_isolated(&cwd, &[], args);
        assert_eq!(code, Some(1), "{args:?}: stderr={err}");
        assert_eq!(err.trim(), EXPECTED_OPENCODE_ERR, "{args:?}");
        assert!(out.is_empty(), "{args:?}: unexpected stdout={out}");
    }
    assert_sentinels_unchanged();

    // 2. Relative roots (`XDG_CONFIG_HOME`, `HOME`, `USERPROFILE`): ignored and refused.
    let rel_env = [
        ("XDG_CONFIG_HOME", "rel-xdg"),
        ("HOME", "rel-home"),
        ("USERPROFILE", "rel-prof"),
    ];
    let (code, out, err) = run_launch_isolated(&cwd, &rel_env, &["launch", "list", "--json"]);
    assert_eq!(code, Some(0), "rel list stderr={err}");
    assert_list_config_paths_null(&out);
    for args in [
        &["launch", "opencode", "--dry-run"][..],
        &["launch", "opencode", "--api-key", "sk-secret-never-write"][..],
    ] {
        let (code, out, err) = run_launch_isolated(&cwd, &rel_env, args);
        assert_eq!(code, Some(1), "{args:?}: stderr={err}");
        assert_eq!(err.trim(), EXPECTED_OPENCODE_ERR, "{args:?}");
        assert!(out.is_empty(), "{args:?}: unexpected stdout={out}");
    }
    assert_sentinels_unchanged();

    // 3. Valid absolute backup root (`XDG_STATE_HOME` + `LOCALAPPDATA`) with unresolved/relative
    //    client roots: live launch must still refuse before writing bearer keys or backup state.
    let state_root = work.join("state");
    let local_root = work.join("local");
    let state_s = state_root.to_str().unwrap();
    let local_s = local_root.to_str().unwrap();
    let backup_only_env = [
        ("XDG_STATE_HOME", state_s),
        ("LOCALAPPDATA", local_s),
        ("XDG_CONFIG_HOME", "rel-xdg"),
        ("HOME", "rel-home"),
    ];
    let (code, out, err) = run_launch_isolated(&cwd, &backup_only_env, &["launch", "list", "--json"]);
    assert_eq!(code, Some(0), "backup-only list stderr={err}");
    assert_list_config_paths_null(&out);

    let (code, out, err) = run_launch_isolated(
        &cwd,
        &backup_only_env,
        &["launch", "opencode", "--api-key", "sk-bearer-must-not-write"],
    );
    assert_eq!(code, Some(1), "backup-only live stderr={err}");
    assert_eq!(err.trim(), EXPECTED_OPENCODE_ERR);
    assert!(out.is_empty(), "unexpected stdout={out}");
    assert!(!state_root.exists(), "backup state root must remain untouched on refusal");
    assert!(!local_root.exists(), "local root must remain untouched on refusal");
    assert_sentinels_unchanged();

    // 4. Explicit absolute `--config-dir` control: succeeds with valid backup root and unresolved
    //    client root, patches only the explicit target, records absolute manifest path, restores cleanly.
    let explicit_dir = work.join("explicit-opencode");
    fs::create_dir_all(&explicit_dir).unwrap();
    let explicit_file = explicit_dir.join("opencode.json");
    let explicit_orig = "{\"theme\":\"explicit\"}\n";
    fs::write(&explicit_file, explicit_orig).unwrap();
    let explicit_s = explicit_dir.to_str().unwrap();

    let (code, out, err) = run_launch_isolated(
        &cwd,
        &backup_only_env,
        &[
            "launch", "opencode", "--config-dir", explicit_s,
            "--api-key", "sk-explicit-bearer", "--json",
        ],
    );
    assert_eq!(code, Some(0), "explicit live stderr={err}");
    let ldoc = json::parse(&out).unwrap();
    assert_eq!(
        ldoc.get("target_path").and_then(Json::as_str),
        Some(explicit_file.to_str().unwrap())
    );
    let patched = fs::read_to_string(&explicit_file).unwrap();
    assert!(patched.contains("sk-explicit-bearer") && patched.contains("\"theme\": \"explicit\""));
    assert_sentinels_unchanged();

    let manifest_path = state_root.join("rustymetal").join("backups").join("manifest.json");
    let mdoc = json::parse(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let entries = mdoc.get("entries").and_then(Json::as_array).unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries[0].get("target_path").and_then(Json::as_str),
        Some(explicit_file.to_str().unwrap())
    );

    let (code, _, err) = run_launch_isolated(&other_cwd, &backup_only_env, &["disconnect", "opencode", "--json"]);
    assert_eq!(code, Some(0), "disconnect explicit stderr={err}");
    assert_eq!(fs::read_to_string(&explicit_file).unwrap(), explicit_orig);

    // 5. Explicit relative `--config-dir`: anchored to an absolute target_path in manifest.json so
    //    `disconnect` from a different working directory restores/removes the exact target.
    let rel_cline = cwd.join("rel-cline");
    fs::create_dir_all(&rel_cline).unwrap();
    let (code, out, err) = run_launch_isolated(
        &cwd,
        &backup_only_env,
        &["launch", "cline", "--config-dir", "rel-cline", "--json"],
    );
    assert_eq!(code, Some(0), "explicit relative stderr={err}");
    let rdoc = json::parse(&out).unwrap();
    let recorded_target = rdoc.get("target_path").and_then(Json::as_str).unwrap();
    assert!(
        Path::new(recorded_target).is_absolute(),
        "manifest target_path must be anchored absolute, got {recorded_target:?}"
    );
    let mdoc2 = json::parse(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let m_target = mdoc2.get("entries").and_then(Json::as_array).unwrap()[0]
        .get("target_path")
        .and_then(Json::as_str)
        .unwrap();
    assert!(Path::new(m_target).is_absolute(), "manifest entry must be absolute: {m_target:?}");
    assert!(rel_cline.join("settings.json").is_file());

    let (code, _, err) = run_launch_isolated(&other_cwd, &backup_only_env, &["disconnect", "cline", "--json"]);
    assert_eq!(code, Some(0), "disconnect anchored from other cwd stderr={err}");
    assert!(!rel_cline.join("settings.json").exists());
    assert_sentinels_unchanged();
}
