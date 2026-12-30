use super::*;

#[test]
fn daemon_offload_embed_metadata_name_and_refused_restart_preserve_state() {
    let td = TempDir::new("embed-restart-guard");
    let model = td.0.join("model-file.gguf");
    let name = "Header-only tied decoder";
    crate::host_embed::write_header_only(
        &model,
        name,
        false,
        false,
        rustymetal::gguf::GgmlType::BF16,
    );
    let cfg_path = td.0.join("models.json");
    fs::write(
        &cfg_path,
        format!(
            r#"{{"models":[{{"alias":"lazy","path":{},"preload":false}}]}}"#,
            Json::String(model.display().to_string()).to_json()
        ),
    )
    .unwrap();
    let port = pick_free_port();
    let live = Command::new(bin())
        .args([
            "serve",
            "--models-config",
            cfg_path.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    struct KillOnDrop(std::process::Child);
    impl Drop for KillOnDrop {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut live = KillOnDrop(live);
    assert_eq!(wait_for_http(port, None), 200);
    let pid = live.0.id() as i32;
    let start = kernels::metal::host::pid_rusage(pid).unwrap().start_abstime;
    let xdg = td.0.join("state");
    let state = xdg.join("rustymetal");
    fs::create_dir_all(&state).unwrap();
    let pid_text = format!("{pid}\n");
    let json_text = format!(
        r#"{{"pid":{pid},"start_abstime":{start},"host":"127.0.0.1","port":{port},"model":"lazy","api_key_set":false}}"#
    );
    fs::write(state.join("serve.pid"), &pid_text).unwrap();
    fs::write(state.join("serve.json"), &json_text).unwrap();
    let daemon = |dry, extra: &[&str]| {
        let mut cmd = Command::new(bin());
        cmd.args(["daemon", "restart", name, "--models-dir"])
            .arg(&td.0);
        if dry {
            cmd.args(["--dry-run", "--json"]);
        }
        cmd.args(["--", "--exact"]).args(extra)
            .env("XDG_STATE_HOME", &xdg)
            .env("XDG_CONFIG_HOME", td.0.join("cfg"))
            .output()
            .unwrap()
    };
    let dry = daemon(true, &["--offload-embed"]);
    assert!(dry.status.success(), "{:?}", dry.stderr);
    assert_eq!(
        json::parse_bytes(&dry.stdout)
            .unwrap()
            .get("model")
            .and_then(Json::as_str),
        Some(name)
    );
    for (extra, diagnostic) in [
        (&["--offload-embed"][..], "--offload-embed requires untied GGUF embeddings (separate output.weight)"),
        (&["--mtp=0", "--mtp-p-min", "0.1"][..], "--mtp-p-min requires --mtp K > 0"),
        (&["--mtp", "0", "--mtp-p-min", "0.1"][..], "--mtp-p-min requires --mtp K > 0"),
        (&["--no-mtp", "--mtp-p-min", "0.1"][..], "--mtp-p-min requires --mtp K > 0"),
    ] {
        let refused = daemon(false, extra);
        assert_eq!(refused.status.code(), Some(2), "{extra:?}");
        assert_eq!(String::from_utf8_lossy(&refused.stderr).trim(), diagnostic);
        assert!(live.0.try_wait().unwrap().is_none());
        assert_eq!(kernels::metal::host::pid_rusage(pid).unwrap().start_abstime, start);
        assert_eq!(fs::read_to_string(state.join("serve.pid")).unwrap(), pid_text);
        assert_eq!(fs::read_to_string(state.join("serve.json")).unwrap(), json_text);
    }
}
