#![allow(clippy::unwrap_used, clippy::expect_used)] // test code

use crate::TmpPath;
use rustymetal::json::{self, Json};
use std::fs;
use std::path::Path;
use std::process::Command;

#[cfg(windows)]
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
        .env_remove("RUSTYMETAL_PORT")
        .env_remove("RUSTYMETAL_MODELS_DIR")
        .env_remove("RUSTYMETAL_DEFAULT_MODEL");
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

#[cfg(windows)]
fn assert_list_config_paths_null(stdout: &str) {
    let doc = json::parse(stdout).unwrap();
    let tools = doc.get("tools").and_then(Json::as_array).unwrap();
    assert_eq!(tools.len(), 6);
    for id in ["opencode", "cline", "open-webui", "editor"] {
        let tool = tools
            .iter()
            .find(|tool| tool.get("id").and_then(Json::as_str) == Some(id))
            .unwrap_or_else(|| panic!("missing {id} in launch list"));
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

#[cfg(windows)]
#[test]
fn windows_launch_refuses_drive_relative_and_rooted_client_roots() {
    use std::path::{Component, Prefix};

    let work = TmpPath::dir("cli-win-partial-roots", "root");
    let cwd = fs::canonicalize(&work).unwrap();
    let Some(Component::Prefix(volume)) = cwd.components().next() else {
        panic!("expected an absolute Windows temp directory: {cwd:?}");
    };
    let drive = match volume.kind() {
        Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => char::from(drive),
        _ => panic!("fixture needs a drive-backed Windows temp directory: {cwd:?}"),
    };
    let client_root = cwd.join("client-root");
    let rooted = client_root.strip_prefix(volume.as_os_str()).unwrap();
    let drive_relative = format!("{drive}:client-root");
    assert!(rooted.has_root() && !rooted.is_absolute());
    assert!(!Path::new(&drive_relative).has_root() && !Path::new(&drive_relative).is_absolute());

    let state_root = cwd.join("state");
    fs::create_dir(&state_root).unwrap();
    let xdg_target = client_root.join("opencode").join("opencode.json");
    let home_target = client_root.join(".config").join("opencode").join("opencode.json");
    let dot_target = cwd.join(".config").join("opencode").join("opencode.json");
    let sentinels = [
        (&xdg_target, b"{\"sentinel\":\"xdg\"}\r\n".as_slice()),
        (&home_target, b"{\"sentinel\":\"home\"}\r\n".as_slice()),
        (&dot_target, b"{\"sentinel\":\"cwd\"}\r\n".as_slice()),
    ];
    for (path, original) in sentinels {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, original).unwrap();
    }

    for root in [drive_relative.as_str(), rooted.to_str().unwrap()] {
        let env = [
            ("XDG_CONFIG_HOME", root),
            ("HOME", root),
            ("XDG_STATE_HOME", state_root.to_str().unwrap()),
        ];
        let (code, out, err) = run_launch_isolated(&cwd, &env, &["launch", "list", "--json"]);
        assert_eq!(code, Some(0), "list with root {root:?}: {err}");
        assert_list_config_paths_null(&out);

        for args in [
            &["launch", "opencode", "--api-key", "test-fixture-token", "--json", "--dry-run"][..],
            &["launch", "opencode", "--api-key", "test-fixture-token", "--json"][..],
        ] {
            let (code, out, err) = run_launch_isolated(&cwd, &env, args);
            assert_eq!(code, Some(1), "{root:?}, {args:?}: {err}");
            assert_eq!(err.trim(), EXPECTED_OPENCODE_ERR, "{root:?}, {args:?}");
            assert!(out.is_empty(), "{root:?}, {args:?}: unexpected stdout {out:?}");
            for (path, original) in sentinels {
                assert_eq!(fs::read(path).unwrap(), original, "modified sentinel {path:?}");
            }
            assert!(fs::read_dir(&state_root).unwrap().next().is_none(), "modified backup state for {root:?}");
        }
    }
}

#[cfg(windows)]
#[test]
fn windows_launch_uses_absolute_unicode_userprofile_and_restores_from_another_cwd() {
    let work = TmpPath::dir("cli-win-userprofile", "root");
    let cwd = work.join("cwd");
    let profile = work.join("Profile café 日本");
    let config_dir = profile.join(".config").join("opencode");
    let target = config_dir.join("opencode.json");
    let xdg_target = cwd.join("rel-xdg").join("opencode").join("opencode.json");
    let home_target = cwd.join("rel-home").join(".config").join("opencode").join("opencode.json");
    let state_root = work.join("state");
    let original = b"{ \"theme\": \"profile\" }\r\n";
    let sentinel = b"{ \"theme\": \"sentinel\" }\r\n";
    assert!(profile.is_absolute());
    fs::create_dir_all(&config_dir).unwrap();
    fs::write(&target, original).unwrap();
    for path in [&xdg_target, &home_target] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, sentinel).unwrap();
    }
    let env = [
        ("XDG_CONFIG_HOME", "rel-xdg"),
        ("HOME", "rel-home"),
        ("USERPROFILE", profile.to_str().unwrap()),
        ("XDG_STATE_HOME", state_root.to_str().unwrap()),
    ];

    let (code, out, err) = run_launch_isolated(&cwd, &env, &["launch", "list", "--json"]);
    assert_eq!(code, Some(0), "list stderr={err}");
    let listed = json::parse(&out).unwrap();
    let opencode = listed.get("tools").and_then(Json::as_array).unwrap().iter()
        .find(|tool| tool.get("id").and_then(Json::as_str) == Some("opencode"))
        .unwrap();
    let listed_dir = Path::new(opencode.get("config_dir").and_then(Json::as_str).unwrap());
    assert_eq!(listed_dir, config_dir);
    assert_eq!(opencode.get("config_dir_exists").and_then(Json::as_bool), Some(true));

    let (code, out, err) = run_launch_isolated(
        &cwd, &env, &["launch", "opencode", "--api-key", "test-profile-token", "--json"],
    );
    assert_eq!(code, Some(0), "profile launch stderr={err}");
    let launched = json::parse(&out).unwrap();
    let launched_target = Path::new(launched.get("target_path").and_then(Json::as_str).unwrap());
    assert_eq!(launched_target, listed_dir.join("opencode.json"));
    assert!(fs::read_to_string(&target).unwrap().contains("test-profile-token"));

    let manifest_path = state_root.join("rustymetal").join("backups").join("manifest.json");
    let manifest = json::parse(&fs::read_to_string(&manifest_path).unwrap()).unwrap();
    let entries = manifest.get("entries").and_then(Json::as_array).unwrap();
    assert_eq!(entries.len(), 1);
    let manifest_target = Path::new(entries[0].get("target_path").and_then(Json::as_str).unwrap());
    assert!(manifest_target.is_absolute());
    assert_eq!(manifest_target, target);
    for path in [&xdg_target, &home_target] {
        assert_eq!(fs::read(path).unwrap(), sentinel, "modified relative config {path:?}");
    }

    let (code, _, err) = run_launch_isolated(&work, &env, &["disconnect", "opencode", "--json"]);
    assert_eq!(code, Some(0), "profile disconnect from another cwd stderr={err}");
    assert_eq!(fs::read(&target).unwrap(), original);
    for path in [&xdg_target, &home_target] {
        assert_eq!(fs::read(path).unwrap(), sentinel, "modified relative config {path:?}");
    }
}

#[cfg(windows)]
#[test]
fn windows_launch_refuses_second_relative_target_while_first_backup_is_active() {
    let work = TmpPath::dir("cli-win-active-backup", "root");
    let first_cwd = work.join("first");
    let second_cwd = work.join("second");
    let config_dir = "client-config";
    let first = first_cwd.join(config_dir).join("opencode.json");
    let second = second_cwd.join(config_dir).join("opencode.json");
    let first_original = b"{ \"theme\": \"first\" }\r\n";
    let second_original = b"{ \"theme\": \"second\" }\r\n";
    for (path, original) in [(&first, first_original.as_slice()), (&second, second_original.as_slice())] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, original).unwrap();
    }
    let state_root = work.join("state");
    assert!(state_root.is_absolute());
    let env = [("XDG_STATE_HOME", state_root.to_str().unwrap())];
    let args = ["launch", "opencode", "--config-dir", config_dir, "--api-key", "test-active-token", "--json"];

    let (code, out, err) = run_launch_isolated(&first_cwd, &env, &args);
    assert_eq!(code, Some(0), "first launch stderr={err}");
    let launched = json::parse(&out).unwrap();
    let recorded_target = launched.get("target_path").and_then(Json::as_str).unwrap();
    assert_eq!(Path::new(recorded_target), first);
    let first_patched = fs::read(&first).unwrap();
    assert_ne!(first_patched, first_original);
    let backups = state_root.join("rustymetal").join("backups");
    let backup = backups.join("opencode.orig.json");
    let manifest = backups.join("manifest.json");
    assert_eq!(fs::read(&backup).unwrap(), first_original);
    let manifest_before = fs::read(&manifest).unwrap();

    let (code, out, err) = run_launch_isolated(&second_cwd, &env, &args);
    assert_eq!(code, Some(1), "second launch stderr={err}");
    assert_eq!(err.trim(), format!("launch opencode: active backup exists for '{recorded_target}' (run `rustymetal disconnect opencode` first)"));
    assert!(out.is_empty(), "unexpected stdout {out:?}");
    assert_eq!(fs::read(&second).unwrap(), second_original);
    assert_eq!(fs::read(&first).unwrap(), first_patched);
    assert_eq!(fs::read(&backup).unwrap(), first_original);
    assert_eq!(fs::read(&manifest).unwrap(), manifest_before);

    let (code, _, err) = run_launch_isolated(&second_cwd, &env, &["disconnect", "opencode", "--json"]);
    assert_eq!(code, Some(0), "disconnect from second cwd stderr={err}");
    assert_eq!(fs::read(&first).unwrap(), first_original);
    assert_eq!(fs::read(&second).unwrap(), second_original);
}

#[cfg(windows)]
pub fn run_windows_launch_refuses_implicit_cwd_config() {
    use std::path::PathBuf;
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

#[cfg(not(windows))]
pub fn run_windows_launch_refuses_implicit_cwd_config() {
    let work = TmpPath::dir("cli_unix_launch_rel_xdg", "root");
    let cwd = work.join("cwd");
    let abs_home = work.join("abs-home");
    let abs_prof = work.join("abs-prof");
    let state_root = work.join("state");
    fs::create_dir_all(&cwd).unwrap();
    fs::create_dir_all(&abs_home).unwrap();
    fs::create_dir_all(&abs_prof).unwrap();

    // Distinct synthetic targets for relative XDG project config, absolute HOME config, and legacy "." fallback.
    let project_file = cwd.join("rel-xdg").join("opencode").join("opencode.json");
    let home_file = abs_home.join(".config").join("opencode").join("opencode.json");
    let dot_file = cwd.join(".config").join("opencode").join("opencode.json");
    let project_orig = "{\"sentinel\":\"rel-xdg-project\"}\n";
    let home_orig = "{\"sentinel\":\"abs-home-user\"}\n";
    let dot_orig = "{\"sentinel\":\"cwd-dot-legacy\"}\n";
    for (path, body) in [
        (&project_file, project_orig),
        (&home_file, home_orig),
        (&dot_file, dot_orig),
    ] {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, body).unwrap();
    }

    let home_s = abs_home.to_str().unwrap();
    let prof_s = abs_prof.to_str().unwrap();
    let state_s = state_root.to_str().unwrap();
    let rel_xdg_env = [
        ("XDG_CONFIG_HOME", "rel-xdg"),
        ("HOME", home_s),
        ("USERPROFILE", prof_s),
        ("XDG_STATE_HOME", state_s),
    ];

    // 1. Unix control: relative XDG_CONFIG_HOME + absolute HOME selects the relative project config in `launch list`.
    let (code, out, err) = run_launch_isolated(&cwd, &rel_xdg_env, &["launch", "list", "--json"]);
    assert_eq!(code, Some(0), "unix list stderr={err}");
    let doc = json::parse(&out).unwrap();
    let tools = doc.get("tools").and_then(Json::as_array).unwrap();
    let opencode = tools
        .iter()
        .find(|t| t.get("id").and_then(Json::as_str) == Some("opencode"))
        .unwrap();
    assert_eq!(
        opencode.get("config_dir").and_then(Json::as_str),
        Some("rel-xdg/opencode"),
        "unix list must keep relative XDG_CONFIG_HOME over absolute HOME: {opencode:?}"
    );
    assert_eq!(opencode.get("config_dir_exists").and_then(Json::as_bool), Some(true));

    // 2. Dry-run selects relative XDG target and leaves all files untouched.
    let (code, out, err) = run_launch_isolated(
        &cwd,
        &rel_xdg_env,
        &["launch", "opencode", "--dry-run", "--json"],
    );
    assert_eq!(code, Some(0), "unix dry-run stderr={err}");
    let dry_doc = json::parse(&out).unwrap();
    assert_eq!(
        dry_doc.get("target_path").and_then(Json::as_str),
        Some("rel-xdg/opencode/opencode.json")
    );
    assert_eq!(fs::read_to_string(&project_file).unwrap(), project_orig);
    assert_eq!(fs::read_to_string(&home_file).unwrap(), home_orig);
    assert_eq!(fs::read_to_string(&dot_file).unwrap(), dot_orig);

    // 3. Live launch patches ONLY the relative XDG project file, preserving absolute HOME untouched.
    let (code, out, err) = run_launch_isolated(
        &cwd,
        &rel_xdg_env,
        &["launch", "opencode", "--api-key", "sk-unix-project", "--json"],
    );
    assert_eq!(code, Some(0), "unix live stderr={err}");
    let live_doc = json::parse(&out).unwrap();
    assert_eq!(
        live_doc.get("target_path").and_then(Json::as_str),
        Some("rel-xdg/opencode/opencode.json")
    );
    assert_eq!(live_doc.get("preserved_existing_backup").and_then(Json::as_bool), Some(false));
    let patched = fs::read_to_string(&project_file).unwrap();
    assert!(patched.contains("sk-unix-project") && patched.contains("\"sentinel\": \"rel-xdg-project\""));
    assert_eq!(fs::read_to_string(&home_file).unwrap(), home_orig, "absolute HOME config must stay untouched");
    assert_eq!(fs::read_to_string(&dot_file).unwrap(), dot_orig);

    // 4. Relaunch with the same relative target preserves the existing relative Unix manifest entry.
    let (code, out, err) = run_launch_isolated(
        &cwd,
        &rel_xdg_env,
        &["launch", "opencode", "--api-key", "sk-unix-relaunch", "--json"],
    );
    assert_eq!(code, Some(0), "unix relaunch stderr={err}");
    let relaunch_doc = json::parse(&out).unwrap();
    assert_eq!(relaunch_doc.get("preserved_existing_backup").and_then(Json::as_bool), Some(true));
    assert_eq!(fs::read_to_string(&home_file).unwrap(), home_orig);

    let (code, _, err) = run_launch_isolated(&cwd, &rel_xdg_env, &["disconnect", "opencode", "--json"]);
    assert_eq!(code, Some(0), "unix disconnect stderr={err}");
    assert_eq!(fs::read_to_string(&project_file).unwrap(), project_orig);
    assert_eq!(fs::read_to_string(&home_file).unwrap(), home_orig);

    // 5. Legacy Unix fallback: with both XDG_CONFIG_HOME and HOME unset (even with USERPROFILE set),
    //    Unix preserves "." fallback and ignores USERPROFILE.
    let unset_env = [("USERPROFILE", prof_s)];
    let (code, out, err) = run_launch_isolated(&cwd, &unset_env, &["launch", "list", "--json"]);
    assert_eq!(code, Some(0), "unix unset list stderr={err}");
    let udoc = json::parse(&out).unwrap();
    let uopencode = udoc
        .get("tools")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .find(|t| t.get("id").and_then(Json::as_str) == Some("opencode"))
        .unwrap();
    assert_eq!(uopencode.get("config_dir").and_then(Json::as_str), Some("./.config/opencode"));
    assert_eq!(uopencode.get("config_dir_exists").and_then(Json::as_bool), Some(true));

    let (code, out, err) = run_launch_isolated(
        &cwd,
        &unset_env,
        &["launch", "opencode", "--dry-run", "--json"],
    );
    assert_eq!(code, Some(0), "unix unset dry-run stderr={err}");
    let udry = json::parse(&out).unwrap();
    assert_eq!(udry.get("target_path").and_then(Json::as_str), Some("./.config/opencode/opencode.json"));
    assert_eq!(fs::read_to_string(&project_file).unwrap(), project_orig);
    assert_eq!(fs::read_to_string(&home_file).unwrap(), home_orig);
    assert_eq!(fs::read_to_string(&dot_file).unwrap(), dot_orig);
}
