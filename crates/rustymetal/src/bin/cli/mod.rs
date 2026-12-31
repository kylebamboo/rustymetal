//! Extracted CLI subcommand modules (`crates/rustymetal/src/bin/cli/`).

pub mod bench;
pub mod bench_share;
pub mod catalog;
pub mod check;
pub mod config;
pub mod curl;
pub mod daemon;
pub mod doctor;
pub mod eval_gates;
pub mod extent;
pub mod extent_compact;
pub(crate) mod flags;
pub mod hf_to_gguf;
pub mod http_client;
pub mod launch;
pub mod launch_agents;
pub mod models;
pub mod prune;
pub mod scorecard;
pub mod setup;
pub mod status;
pub mod tune;

#[cfg(test)]
#[path = "tests.rs"]
mod s1_tests;

#[cfg(test)]
mod build_script {
    include!("../../../build.rs");
}

#[cfg(test)]
mod tests {
    use super::build_script::resolve_git_sha;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rustymetal-build-sha-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            if let Err(e) = fs::create_dir_all(&dir) {
                panic!("create temp dir {}: {e}", dir.display());
            }
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn git_sha_fallback_unknown() {
        // 1. Missing .git directory -> "unknown"
        let empty = TempDir::new("missing");
        let (sha, watches) = resolve_git_sha(&empty.0);
        assert_eq!(sha, "unknown");
        assert!(watches.is_empty());

        // 2. Malformed / uppercase / short HEAD -> "unknown"
        let bad = TempDir::new("bad-head");
        let git_dir = bad.0.join(".git");
        if let Err(e) = fs::create_dir_all(&git_dir) {
            panic!("mkdir .git: {e}");
        }
        for content in [
            "not-a-sha\n",
            "0123456789abcdef0123456789abcdef0123456\n", // 39 chars
            "0123456789ABCDEF0123456789abcdef01234567\n", // uppercase
            "ref: ../escape\n",
            "ref: refs/heads/nonexistent\n",
        ] {
            if let Err(e) = fs::write(git_dir.join("HEAD"), content) {
                panic!("write HEAD: {e}");
            }
            let (got, _) = resolve_git_sha(&bad.0);
            assert_eq!(got, "unknown", "expected unknown for HEAD={content:?}");
        }

        // 3. Broken worktree .git file -> "unknown"
        let bad_wt = TempDir::new("bad-wt");
        if let Err(e) = fs::write(bad_wt.0.join(".git"), "not-a-gitdir-pointer\n") {
            panic!("write .git file: {e}");
        }
        let (got, _) = resolve_git_sha(&bad_wt.0);
        assert_eq!(got, "unknown");
    }

    #[test]
    fn git_sha_resolves_detached_symbolic_packed_and_worktree() {
        let sample = "0123456789abcdef0123456789abcdef01234567";
        let packed_sha = "fedcba9876543210fedcba9876543210fedcba98";

        // Detached HEAD
        let det = TempDir::new("detached");
        let g = det.0.join(".git");
        if let Err(e) = fs::create_dir_all(&g) {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(g.join("HEAD"), format!("{sample}\n")) {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&det.0);
        assert_eq!(sha, sample);
        assert!(watches.contains(&g.join("HEAD")));

        // Symbolic loose ref
        let sym = TempDir::new("symbolic");
        let sg = sym.0.join(".git");
        let ref_path = sg.join("refs/heads/main");
        if let Err(e) = fs::create_dir_all(sg.join("refs/heads")) {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(sg.join("HEAD"), "ref: refs/heads/main\n") {
            panic!("write: {e}");
        }
        if let Err(e) = fs::write(&ref_path, format!("{sample}\n")) {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&sym.0);
        assert_eq!(sha, sample);
        assert!(watches.contains(&sg.join("HEAD")));
        assert!(watches.contains(&ref_path));

        // Packed ref fallback
        let pack = TempDir::new("packed");
        let pg = pack.0.join(".git");
        if let Err(e) = fs::create_dir_all(&pg) {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(pg.join("HEAD"), "ref: refs/heads/release\n") {
            panic!("write: {e}");
        }
        if let Err(e) = fs::write(
            pg.join("packed-refs"),
            format!("# pack-refs\n{packed_sha} refs/heads/release\n"),
        ) {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&pack.0);
        assert_eq!(sha, packed_sha);
        assert!(watches.contains(&pg.join("packed-refs")));

        // Git worktree (.git file + commondir)
        let wt_root = TempDir::new("worktree");
        let main_git = wt_root.0.join("main-git");
        let wt_git = main_git.join("worktrees/dev");
        let checkout = wt_root.0.join("checkout");
        if let Err(e) = fs::create_dir_all(main_git.join("refs/heads"))
            .and_then(|()| fs::create_dir_all(&wt_git))
            .and_then(|()| fs::create_dir_all(&checkout))
        {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(checkout.join(".git"), format!("gitdir: {}\n", wt_git.display()))
            .and_then(|()| fs::write(wt_git.join("commondir"), "../..\n"))
            .and_then(|()| fs::write(wt_git.join("HEAD"), "ref: refs/heads/feat\n"))
            .and_then(|()| fs::write(main_git.join("refs/heads/feat"), format!("{sample}\n")))
        {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&checkout);
        assert_eq!(sha, sample);
        assert!(watches.contains(&wt_git.join("HEAD")));
        let want_ref = fs::canonicalize(main_git.join("refs/heads/feat"))
            .unwrap_or_else(|e| panic!("canonicalize ref: {e}"));
        assert!(
            watches.iter().any(|p| fs::canonicalize(p).ok().as_ref() == Some(&want_ref)),
            "expected ref watch for {}, got {watches:?}",
            want_ref.display()
        );

        // Compiled RUSTYMETAL_GIT_SHA env var is always 40 lowercase hex or "unknown"
        let compiled = env!("RUSTYMETAL_GIT_SHA");
        assert!(
            compiled == "unknown"
                || (compiled.len() == 40
                    && compiled.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))),
            "unexpected RUSTYMETAL_GIT_SHA: {compiled:?}"
        );
    }

    #[test]
    fn daemon_spawn_spec_never_leaks_api_key_and_enforces_loopback() {
        use super::daemon::{
            build_serve_spawn_spec, format_startup_log_line, is_loopback_host,
        };
        let secret = "sk-super-secret-daemon-key";
        let spec = build_serve_spawn_spec(
            "127.0.0.1", 8080, "/tmp/q.gguf", Some("q"), Some(8192), Some("2"),
            &[], Some(secret.into()), false,
        )
        .unwrap_or_else(|e| panic!("unexpected err: {e}"));
        assert!(spec.args.contains(&"--metrics".to_string()));
        assert!(!spec.args.iter().any(|a| a.contains("--api-key") || a.contains(secret)));
        assert_eq!(spec.env_api_key.as_deref(), Some(secret));
        assert!(spec.api_key_set);
        let log_line = format_startup_log_line(&spec, 4242);
        assert!(!log_line.contains(secret) && log_line.contains("api_key_set=true"));
        for forbidden in [
            vec!["--api-key".into(), secret.into()],
            vec!["--api-key=secret".into()],
            vec!["--host".into(), "0.0.0.0".into()],
            vec!["--host=0.0.0.0".into()],
            vec!["-p".into(), "9000".into()],
            vec!["-p=9000".into()],
            vec!["--port".into(), "9000".into()],
            vec!["--port=9000".into()],
            vec!["--alias".into(), "q".into()],
            vec!["--alias=q".into()],
            vec!["--ctx-size".into(), "4096".into()],
            vec!["--ctx-size=4096".into()],
            vec!["-c".into(), "4096".into()],
            vec!["-c=4096".into()],
            vec!["--slots".into(), "2".into()],
            vec!["--slots=2".into()],
            vec!["-np".into(), "2".into()],
            vec!["-np=2".into()],
            vec!["--parallel".into(), "2".into()],
            vec!["--parallel=2".into()],
            vec!["-m".into(), "/tmp/other.gguf".into()],
            vec!["-m=/tmp/other.gguf".into()],
            vec!["--model".into(), "/tmp/other.gguf".into()],
            vec!["--model=/tmp/other.gguf".into()],
        ] {
            let err = build_serve_spawn_spec(
                "127.0.0.1", 8080, "/tmp/q.gguf", None, None, None, &forbidden, None, false,
            )
            .err()
            .unwrap_or_else(|| panic!("expected passthrough refusal for {forbidden:?}"));
            if forbidden[0].starts_with("--api-key") {
                assert_eq!(err, "daemon: REFUSED: do not pass --api-key after '--' (kept off argv)");
            } else {
                assert_eq!(
                    err,
                    format!("daemon: REFUSED: pass '{}' before '--' so bind policy and state stay enforced", forbidden[0])
                );
            }
        }
        for mc in [
            vec!["--models-config".into(), "/tmp/m.json".into()],
            vec!["--models-config=/tmp/m.json".into()],
        ] {
            assert_eq!(
                build_serve_spawn_spec("127.0.0.1", 8080, "/tmp/q.gguf", None, None, None, &mc, None, false)
                    .err()
                    .as_deref(),
                Some("daemon: REFUSED: --models-config is not supported in single-model daemon mode"),
                "{mc:?}"
            );
        }
        assert!(
            build_serve_spawn_spec(
                "127.0.0.1", 8080, "/tmp/q.gguf", None, None, None,
                &["--attn".into(), "flash".into(), "--kv-quant=q8".into()], None, false,
            )
            .is_ok()
        );
        let refused = build_serve_spawn_spec(
            "0.0.0.0", 8080, "/tmp/q.gguf", None, None, None, &[], None, false,
        );
        assert_eq!(
            refused.err().as_deref(),
            Some("daemon: REFUSED: non-loopback bind '0.0.0.0' without api_key (pass --allow-unauthenticated-bind to override)")
        );
        assert!(build_serve_spawn_spec("0.0.0.0", 8080, "/tmp/q.gguf", None, None, None, &[], None, true).is_ok());
        assert!(build_serve_spawn_spec("0.0.0.0", 8080, "/tmp/q.gguf", None, None, None, &[], Some(secret.into()), false).is_ok());
        assert!(is_loopback_host("127.0.0.1") && is_loopback_host("::1") && is_loopback_host("[::1]") && is_loopback_host("localhost"));
        assert!(!is_loopback_host("0.0.0.0") && !is_loopback_host("192.168.1.10"));
    }

    #[test]
    fn daemon_state_permissions_0700_0600_and_stale_pid_clears_without_signaling() {
        use super::daemon::{DaemonState, StopOutcome, open_log_file, stop_daemon_with, write_state};
        use kernels::metal::host::PidRusage;
        use std::os::unix::fs::PermissionsExt;
        use std::time::Duration;

        let dir = TempDir::new("daemon-state");
        let state_dir = dir.0.join("state");
        let state = DaemonState {
            pid: 42424,
            start_abstime: 999_000_111,
            host: "127.0.0.1".into(),
            port: 8080,
            model: "qwen3-8b.gguf".into(),
            api_key_set: true,
        };
        write_state(&state_dir, &state).unwrap_or_else(|e| panic!("write_state: {e}"));
        drop(open_log_file(&state_dir).unwrap_or_else(|e| panic!("open_log_file: {e}")));

        assert_eq!(fs::metadata(&state_dir).map(|m| m.permissions().mode() & 0o777).ok(), Some(0o700));
        for f in ["serve.pid", "serve.json", "serve.log"] {
            assert_eq!(
                fs::metadata(state_dir.join(f)).map(|m| m.permissions().mode() & 0o777).ok(),
                Some(0o600),
                "{f}"
            );
        }
        let raw = fs::read_to_string(state_dir.join("serve.json")).unwrap_or_default();
        assert!(raw.contains("\"api_key_set\": true") && !raw.contains("\"api_key\":"));

        let mut signaled = false;
        let stop = stop_daemon_with(
            &state_dir,
            Duration::from_millis(100),
            |_| Ok(PidRusage { resident_size: 1024, phys_footprint: 1024, peak_phys_footprint: None, start_abstime: 111_222_333 }),
            |_| Some("rustymetal".into()),
            |_, _, _| { signaled = true; Ok(()) },
        )
        .unwrap_or_else(|e| panic!("stop: {e}"));
        assert!(!signaled);
        assert_eq!(
            stop,
            StopOutcome::AlreadyStopped {
                stale_note: Some("daemon: note: stale serve.pid (42424) start_abstime mismatch; cleared state".into())
            }
        );
        assert!(!state_dir.join("serve.pid").exists() && !state_dir.join("serve.json").exists());
    }
}

#[cfg(test)]
mod windows_cli_tests {
    use super::{config, curl, daemon, models, tune};
    use kernels::metal::host::{HostError, PidRusage};
    use rustymetal::json::{self, Json};
    use rustymetal::preflight::autotune::{TuneProfileKey, default_tune_profile_path_from};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rustymetal-win-cli-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            if let Err(e) = fs::create_dir_all(&dir) {
                panic!("create temp dir {}: {e}", dir.display());
            }
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn windows_daemon_identity_keeps_live_state_and_signals() {
        let dir = TempDir::new("daemon-id");
        let state_dir = dir.0.join("state");
        let state = daemon::DaemonState {
            pid: 5150,
            start_abstime: 777_888_999,
            host: "127.0.0.1".into(),
            port: 8080,
            model: "qwen3-8b.gguf".into(),
            api_key_set: false,
        };
        daemon::write_state(&state_dir, &state).unwrap_or_else(|e| panic!("write_state: {e}"));

        let expected_name = daemon::EXPECTED_PROC_NAME;
        if cfg!(windows) {
            assert_eq!(expected_name, "rustymetal.exe");
        } else {
            assert_eq!(expected_name, "rustymetal");
        }
        let ru = PidRusage {
            resident_size: 4096,
            phys_footprint: 4096,
            peak_phys_footprint: None,
            start_abstime: state.start_abstime,
        };

        let checked = daemon::check_and_clean_state_with(
            &state_dir,
            |_| Ok(ru),
            |_| Some(expected_name.to_string()),
        );
        assert!(matches!(checked, daemon::CheckedState::Running { .. }));
        assert!(state_dir.join("serve.pid").exists());
        assert!(state_dir.join("serve.json").exists());

        let mut signaled: Option<(i32, u64, String)> = None;
        let alive = std::sync::atomic::AtomicBool::new(true);
        let outcome = daemon::stop_daemon_with(
            &state_dir,
            Duration::from_millis(200),
            |_| if alive.load(Ordering::SeqCst) { Ok(ru) } else { Err(HostError::NoSuchProcess) },
            |_| Some(expected_name.to_string()),
            |pid, start, proc_name| {
                signaled = Some((pid, start, proc_name.to_string()));
                alive.store(false, Ordering::SeqCst);
                Ok(())
            },
        )
        .unwrap_or_else(|e| panic!("stop_daemon_with: {e}"));
        assert_eq!(signaled, Some((state.pid, state.start_abstime, expected_name.to_string())));
        assert_eq!(
            outcome,
            daemon::StopOutcome::Stopped {
                pid: state.pid,
                signaled: true,
                stale_note: None,
            }
        );
        assert!(!state_dir.join("serve.pid").exists() && !state_dir.join("serve.json").exists());
    }

    #[test]
    fn windows_cli_defaults_use_local_app_data() {
        let dir = TempDir::new("local-app-data");
        let abs_local = dir.0.as_path();
        assert!(abs_local.is_absolute());

        // When neither XDG_* nor HOME is set on Windows, absolute LocalAppData anchors
        // config, daemon state/backups, and tune cache.
        assert_eq!(
            config::resolve_config_path_from(true, None, None, Some(abs_local)),
            Some(abs_local.join("rustymetal").join("config").join("config.json"))
        );
        assert_eq!(
            daemon::resolve_state_dir_from(true, None, None, Some(abs_local)),
            Some(abs_local.join("rustymetal").join("state"))
        );
        assert_eq!(
            default_tune_profile_path_from(true, None, None, Some(abs_local)),
            Some(abs_local.join("rustymetal").join("cache").join("tune_profile.json"))
        );

        // Scrubbed or relative Windows env must NEVER fall back to CWD (.config / .local).
        let rel = Path::new("relative-local-appdata");
        for (xdg, home, local) in [
            (None, None, None),
            (None, None, Some(rel)),
            (Some(rel), None, None),
            (None, Some(rel), None),
            (Some(Path::new("")), Some(Path::new("")), Some(Path::new(""))),
        ] {
            assert_eq!(config::resolve_config_path_from(true, xdg, home, local), None);
            assert_eq!(daemon::resolve_state_dir_from(true, xdg, home, local), None);
            assert_eq!(default_tune_profile_path_from(true, xdg, home, local), None);
        }

        // Read-only config load treats an unresolved Windows config path (`None`) as absent
        // instead of reading a CWD `.config/rustymetal/config.json`.
        let resolved = config::load_resolved_with_path(
            None,
            &config::EnvOverrides::default(),
            &config::CliOverrides::default(),
        )
        .unwrap_or_else(|e| panic!("load_resolved_with_path(None): {e}"));
        assert_eq!(resolved.host, config::DEFAULT_HOST);
        assert_eq!(resolved.port, config::DEFAULT_PORT);
        assert_eq!(resolved.api_key, None);

        // Unix defaults remain unchanged when XDG_* and HOME are unset.
        assert_eq!(
            config::resolve_config_path_from(false, None, None, None),
            Some(PathBuf::from(".config").join("rustymetal").join("config.json"))
        );
        assert_eq!(
            daemon::resolve_state_dir_from(false, None, None, None),
            Some(PathBuf::from(".local").join("state").join("rustymetal"))
        );
        assert_eq!(default_tune_profile_path_from(false, None, None, Some(abs_local)), None);

        // Explicit absolute XDG_* and HOME overrides retain precedence over LocalAppData.
        let xdg = dir.0.join("xdg");
        let home = dir.0.join("home");
        for windows in [false, true] {
            assert_eq!(
                config::resolve_config_path_from(windows, Some(&xdg), Some(&home), Some(abs_local)),
                Some(xdg.join("rustymetal").join("config.json"))
            );
            assert_eq!(
                config::resolve_config_path_from(windows, None, Some(&home), Some(abs_local)),
                Some(home.join(".config").join("rustymetal").join("config.json"))
            );
            assert_eq!(
                daemon::resolve_state_dir_from(windows, Some(&xdg), Some(&home), Some(abs_local)),
                Some(xdg.join("rustymetal"))
            );
            assert_eq!(
                daemon::resolve_state_dir_from(windows, None, Some(&home), Some(abs_local)),
                Some(home.join(".local").join("state").join("rustymetal"))
            );
            assert_eq!(
                default_tune_profile_path_from(windows, Some(&xdg), Some(&home), Some(abs_local)),
                Some(xdg.join("rustymetal").join("tune_profile.json"))
            );
            assert_eq!(
                default_tune_profile_path_from(windows, None, Some(&home), Some(abs_local)),
                Some(home.join(".cache").join("rustymetal").join("tune_profile.json"))
            );
        }
    }

    #[test]
    fn windows_curl_uses_system_directory() {
        let dir = TempDir::new("sys32");
        let sys_dir = dir.0.as_path();
        let fake_curl = sys_dir.join("curl.exe");
        if let Err(e) = fs::write(&fake_curl, b"stub") {
            panic!("write stub curl.exe: {e}");
        }

        // Unix keeps /usr/bin/curl unchanged.
        assert_eq!(
            curl::resolve_curl_bin_from(false, Some(sys_dir), |_| false),
            Ok(PathBuf::from("/usr/bin/curl"))
        );
        // Windows resolves absolute <System32>\curl.exe when present.
        assert_eq!(
            curl::resolve_curl_bin_from(true, Some(sys_dir), |p| p.is_file()),
            Ok(fake_curl.clone())
        );
        // Missing curl.exe returns explicit platform diagnostic.
        let missing = curl::resolve_curl_bin_from(true, Some(sys_dir), |_| false)
            .err()
            .unwrap_or_else(|| panic!("expected missing curl.exe error"));
        assert_eq!(missing.exit_code(), 1);
        assert!(missing.message().contains("required Windows curl binary not found"));
        assert!(missing.message().contains(&fake_curl.display().to_string()));
        // Relative or absent SystemDirectory fails closed.
        assert!(curl::resolve_curl_bin_from(true, None, |_| true).is_err());
        assert!(curl::resolve_curl_bin_from(true, Some(Path::new("System32")), |_| true).is_err());

        // Plan JSON surfaces the shared resolution result verbatim (both available and unavailable).
        let plan = models::prepare_pull_plan("qwen3-8b", sys_dir, None, None)
            .unwrap_or_else(|e| panic!("plan: {e}"));
        let ok_js = models::render_pull_plan_json_with_curl(&plan, true, Ok(fake_curl.as_path()));
        let ok_parsed = json::parse(&ok_js).unwrap_or_else(|e| panic!("ok json: {e}"));
        assert_eq!(
            ok_parsed.get("curl_bin").and_then(Json::as_str),
            Some(fake_curl.display().to_string().as_str())
        );
        assert_eq!(ok_parsed.get("curl_available").and_then(Json::as_bool), Some(true));
        assert!(ok_parsed.get("curl_error").is_some_and(Json::is_null));

        let err_js = models::render_pull_plan_json_with_curl(&plan, true, Err(missing.message()));
        let err_parsed = json::parse(&err_js).unwrap_or_else(|e| panic!("err json: {e}"));
        assert!(err_parsed.get("curl_bin").is_some_and(Json::is_null));
        assert_eq!(err_parsed.get("curl_available").and_then(Json::as_bool), Some(false));
        assert_eq!(err_parsed.get("curl_error").and_then(Json::as_str), Some(missing.message()));

        let live_js = models::render_pull_plan_json(&plan, true);
        let live_parsed = json::parse(&live_js).unwrap_or_else(|e| panic!("live json: {e}"));
        match curl::resolve_curl_bin() {
            Ok(p) => {
                assert_eq!(
                    live_parsed.get("curl_bin").and_then(Json::as_str),
                    Some(p.display().to_string().as_str())
                );
                assert_eq!(live_parsed.get("curl_available").and_then(Json::as_bool), Some(true));
                assert!(live_parsed.get("curl_error").is_some_and(Json::is_null));
            }
            Err(e) => {
                assert!(live_parsed.get("curl_bin").is_some_and(Json::is_null));
                assert_eq!(live_parsed.get("curl_available").and_then(Json::as_bool), Some(false));
                assert_eq!(live_parsed.get("curl_error").and_then(Json::as_str), Some(e.message()));
            }
        }
    }

    #[test]
    fn windows_tune_ledger_appends_and_flushes() {
        let dir = TempDir::new("ledger");
        let ledger_path = dir.0.join("cache").join("ledger.jsonl");
        let make_entry = |ts: u64, candidate: &str| tune::profile_io::LedgerEntry {
            ts_unix_secs: ts,
            key: TuneProfileKey {
                topology_key: "qwen3-8b".into(),
                ..Default::default()
            },
            lever: "slots".into(),
            candidate: candidate.into(),
            accepted: true,
            gate: Some("ci".into()),
            detail: "ok".into(),
            message: None,
            primary_ci_lo_a1: Some(1.05),
            primary_ci_lo_a2: None,
            secondary_ratio_a1: Some(0.99),
            secondary_ratio_a2: None,
            thermal_state: None,
            power_source: None,
            invalidations: 0,
            command: "rustymetal tune".into(),
        };
        let e1 = make_entry(100, "2");
        let e2 = make_entry(200, "4");
        tune::profile_io::append_ledger_entry(&ledger_path, &e1)
            .unwrap_or_else(|e| panic!("first append: {e}"));
        tune::profile_io::append_ledger_entry(&ledger_path, &e2)
            .unwrap_or_else(|e| panic!("second append: {e}"));
        let text = fs::read_to_string(&ledger_path).unwrap_or_else(|e| panic!("read ledger: {e}"));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], e1.to_json_line());
        assert_eq!(lines[1], e2.to_json_line());
    }

    #[test]
    fn windows_launch_implicit_client_dir_rejects_relative_and_missing_roots() {
        use super::launch_agents;
        let dir = TempDir::new("launch-roots");
        let xdg = dir.0.join("xdg");
        let home = dir.0.join("home");
        let profile = dir.0.join("profile");

        // Absolute XDG_CONFIG_HOME > HOME > USERPROFILE on Windows.
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(true, "opencode", Some(&xdg), Some(&home), Some(&profile)),
            Some(xdg.join("opencode"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(true, "opencode", Some(Path::new("rel-xdg")), Some(&home), Some(&profile)),
            Some(home.join(".config").join("opencode"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(true, "opencode", None, Some(Path::new("rel-home")), Some(&profile)),
            Some(profile.join(".config").join("opencode"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(true, "cline", None, None, Some(&profile)),
            Some(profile.join(".cline"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(true, "open-webui", None, None, Some(&profile)),
            Some(profile.join(".open-webui"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(true, "editor", None, None, Some(&profile)),
            Some(profile.join(".continue"))
        );

        // Absent or relative roots never fall back to CWD (".") on Windows.
        for tool in ["opencode", "cline", "open-webui", "editor"] {
            assert_eq!(
                launch_agents::resolve_default_config_dir_from(true, tool, None, None, None),
                None
            );
            assert_eq!(
                launch_agents::resolve_default_config_dir_from(
                    true,
                    tool,
                    Some(Path::new("rel-xdg")),
                    Some(Path::new("rel-home")),
                    Some(Path::new("rel-prof")),
                ),
                None
            );
        }

        // Unix (`windows = false`) preserves relative XDG_CONFIG_HOME > HOME > "." and ignores USERPROFILE.
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(
                false,
                "opencode",
                Some(Path::new("rel-xdg")),
                Some(&home),
                Some(&profile),
            ),
            Some(PathBuf::from("rel-xdg").join("opencode"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(
                false,
                "cline",
                Some(Path::new("rel-xdg")),
                Some(&home),
                Some(&profile),
            ),
            Some(PathBuf::from("rel-xdg").join("cline"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(
                false,
                "opencode",
                None,
                Some(Path::new("rel-home")),
                Some(&profile),
            ),
            Some(PathBuf::from("rel-home").join(".config").join("opencode"))
        );
        assert_eq!(
            launch_agents::resolve_default_config_dir_from(
                false,
                "opencode",
                None,
                None,
                Some(&profile),
            ),
            Some(PathBuf::from(".").join(".config").join("opencode"))
        );
        for windows in [true, false] {
            assert_eq!(
                launch_agents::resolve_default_config_dir_from(
                    windows,
                    "claude",
                    Some(&xdg),
                    Some(&home),
                    Some(&profile),
                ),
                None
            );
        }
    }
}
