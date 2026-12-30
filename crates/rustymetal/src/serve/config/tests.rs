use super::*;

#[test]
fn models_config_refuses_cli_flags_it_would_not_apply() {
    assert!(check_models_config_cli_flags(["--models-config", "--host", "-p", "--metrics", "--memory-budget", "--api-key"]).is_ok());
    let err = check_models_config_cli_flags(["--port", "--ctx-size", "--low-mem", "--ctx-size", "-m"]).unwrap_err().to_string();
    assert!(err.contains("--ctx-size (set \"ctx_size\""), "{err}");
    assert!(err.contains("--low-mem (no --models-config equivalent)"), "{err}");
    assert!(err.contains("-m (set \"models[].path\" in the file)"), "{err}");
    assert_eq!(err.matches("--ctx-size").count(), 1, "{err}");
    assert!(!err.contains("--port ("), "{err}");
}

#[test]
fn model_specs_take_an_alias_and_an_mmproj() {
    let spec = |s: &str| parse_model_spec(s);
    assert_eq!(spec("a.gguf"), (None, "a.gguf".into(), vec![]));
    assert_eq!(spec("vl=/m/a.gguf"), (Some("vl".into()), "/m/a.gguf".into(), vec![]));
    assert_eq!(spec("vl=/m/a.gguf,mmproj=/m/p.gguf"), (Some("vl".into()), "/m/a.gguf".into(), vec!["/m/p.gguf".into()]));
    assert_eq!(
        spec("omni=/m/a.gguf,mmproj=/m/vis.gguf,mmproj=/m/aud.gguf"),
        (Some("omni".into()), "/m/a.gguf".into(), vec!["/m/vis.gguf".into(), "/m/aud.gguf".into()])
    );
    assert_eq!(spec("/m/a.gguf,mmproj=/m/p.gguf"), (None, "/m/a.gguf".into(), vec!["/m/p.gguf".into()]));
    assert_eq!(spec("vl=/m/a.gguf,mmproj="), (Some("vl".into()), "/m/a.gguf".into(), vec![]), "an empty suffix is dropped");
}

#[test]
fn mmproj_is_a_per_model_config_key_with_defaults() {
    let cfg = parse_router_config_json(
        r#"{ "defaults": { "image_max_tokens": 256 },
             "models": [ { "alias": "vl", "path": "/m/a.gguf", "mmproj": "/m/p.gguf", "image_min_tokens": 8 },
                         { "alias": "txt", "path": "/m/b.gguf" } ] }"#,
    );
    // limits inherited from defaults reach models with a projector and are ignored by the rest
    let cfg = cfg.unwrap();
    assert_eq!(cfg.models[0].image_tokens, (Some(8), Some(256)));
    assert_eq!(cfg.models[1].image_tokens, (None, None));
    // limits set on a model without a projector, and a projector under defaults, are refused
    let bad = r#"{ "models": [ { "alias": "t", "path": "/m/b.gguf", "image_max_tokens": 64 } ] }"#;
    assert!(parse_router_config_json(bad).unwrap_err().to_string().contains("need \"mmproj\""));
    let bad = r#"{ "defaults": { "mmproj": "/m/p.gguf" }, "models": [ { "path": "/m/b.gguf" } ] }"#;
    assert!(parse_router_config_json(bad).unwrap_err().to_string().contains("per-model"));
    let cfg = parse_router_config_json(
        r#"{ "models": [ { "alias": "vl", "path": "/m/a.gguf", "mmproj": "/m/p.gguf", "image_min_tokens": 8, "image_max_tokens": 64 },
                         { "alias": "txt", "path": "/m/b.gguf" } ] }"#,
    )
    .unwrap();
    assert_eq!(cfg.models[0].mmproj, vec![PathBuf::from("/m/p.gguf")]);
    assert_eq!(cfg.models[0].image_tokens, (Some(8), Some(64)));
    assert!(cfg.models[1].mmproj.is_empty() && cfg.models[1].image_tokens == (None, None));
    let dual = parse_router_config_json(
        r#"{ "models": [ { "alias": "omni", "path": "/m/a.gguf", "mmproj": ["/m/vis.gguf", "/m/aud.gguf"], "embeddings": true, "pooling": "last" } ] }"#,
    )
    .unwrap();
    assert_eq!(dual.models[0].mmproj, vec![PathBuf::from("/m/vis.gguf"), PathBuf::from("/m/aud.gguf")]);
    assert!(dual.models[0].serve.embeddings_only);
    assert_eq!(dual.models[0].serve.default_pooling, Some(crate::bert::Pooling::Last));
    let err = check_models_config_cli_flags(["--mmproj", "--image-max-tokens"]).unwrap_err().to_string();
    assert!(err.contains("--mmproj (set \"mmproj\""), "{err}");
}

#[test]
fn parses_router_config_with_defaults_and_overrides() {
    let cfg = parse_router_config_json(
        r#"{
            "host": "0.0.0.0",
            "port": 9090,
            "metrics": true,
            "memory_budget": "48G",
            "default_model": "chat",
            "defaults": { "ctx_size": 8192, "prefill_chunk": 512, "max_queue_depth": 32 },
            "models": [
                { "alias": "chat", "path": "/tmp/a.gguf", "slots": 4, "weight": 3, "pinned": true },
                { "alias": "embed", "path": "/tmp/b.gguf", "slots": 1, "preload": false }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.router.host, "0.0.0.0");
    assert_eq!(cfg.router.port, 9090);
    assert!(cfg.router.metrics);
    assert!(!cfg.router.auto_load);
    assert_eq!(cfg.router.memory_budget_bytes, Some(48u64 << 30));
    assert_eq!(cfg.models.len(), 2);
    assert_eq!(cfg.models[0].serve.ctx_size, 8192);
    assert_eq!(cfg.models[0].serve.prefill_chunk, 512);
    assert_eq!(cfg.models[0].weight, 3);
    assert!(cfg.models[0].pinned);
    assert!(cfg.models[0].preload);
    assert!(!cfg.models[1].preload);
    assert_eq!(cfg.models[1].max_queue_depth, 32);
}

#[test]
fn empty_router_api_key_is_unset() {
    let cfg = parse_router_config_json(r#"{"api_key":"","models":[{"path":"model.gguf"}]}"#).unwrap();
    assert_eq!(cfg.router.api_key, None);
}

#[test]
fn mtp_draft_p_min_validation_and_json_parsing() {
    assert!(ServeConfig { mtp_draft_p_min: 0.0, ..ServeConfig::default() }.validate().is_ok());
    assert!(ServeConfig { mtp_draft_p_min: 1.0, ..ServeConfig::default() }.validate().is_ok());
    assert!(ServeConfig { mtp_draft_p_min: 1.5, ..ServeConfig::default() }.validate().is_err());
    assert!(ServeConfig { mtp_draft_p_min: -0.1, ..ServeConfig::default() }.validate().is_err());
    assert!(ServeConfig { mtp_draft_p_min: f32::NAN, ..ServeConfig::default() }.validate().is_err());

    let cfg = parse_router_config_json(
        r#"{
            "defaults": { "mtp_draft_p_min": 0.35 },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "mtp_draft_p_min": 0.75 }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.models[0].serve.mtp_draft_p_min, 0.35);
    assert_eq!(cfg.models[1].serve.mtp_draft_p_min, 0.75);

    let err = check_models_config_cli_flags(["--mtp-p-min"]).unwrap_err().to_string();
    assert!(
        err.contains("--mtp-p-min (set \"mtp_draft_p_min\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
}

#[test]
fn prefill_time_budget_ms_json_validation_and_flag_allowed() {
    let cfg = parse_router_config_json(r#"{ "models": [ { "alias": "a", "path": "/tmp/a.gguf" } ] }"#).unwrap();
    assert_eq!(cfg.router.prefill_time_budget_ms, None);
    assert!(cfg.router.validate().is_ok());

    let cfg = parse_router_config_json(
        r#"{ "prefill_time_budget_ms": 40, "models": [ { "alias": "a", "path": "/tmp/a.gguf" } ] }"#,
    )
    .unwrap();
    assert_eq!(cfg.router.prefill_time_budget_ms, Some(40));

    let err = parse_router_config_json(
        r#"{ "prefill_time_budget_ms": 0, "models": [ { "alias": "a", "path": "/tmp/a.gguf" } ] }"#,
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == "--prefill-time-budget-ms must be >= 1"), "{err:?}");
    let err = RouterConfig { prefill_time_budget_ms: Some(0), ..RouterConfig::default() }.validate().unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == "--prefill-time-budget-ms must be >= 1"), "{err:?}");
    assert!(RouterConfig { prefill_time_budget_ms: Some(1), ..RouterConfig::default() }.validate().is_ok());

    for bad in ["-1", "1.5", "\"40\"", "null_not_a_number"] {
        let text = format!(
            r#"{{ "prefill_time_budget_ms": {bad}, "models": [ {{ "alias": "a", "path": "/tmp/a.gguf" }} ] }}"#
        );
        assert!(parse_router_config_json(&text).is_err(), "{bad} should be refused");
    }

    assert!(check_models_config_cli_flags(["--models-config", "--prefill-time-budget-ms"]).is_ok());
    let err = check_models_config_cli_flags(["--prefill-time-budget-ms", "--ctx-size"]).unwrap_err().to_string();
    assert!(err.contains("--ctx-size (set \"ctx_size\""), "{err}");
    assert!(!err.contains("--prefill-time-budget-ms ("), "refused list must not name it: {err}");
}

#[test]
fn mtp_min_accept_validation_and_json_parsing() {
    assert_eq!(ServeConfig::default().mtp_min_accept, crate::mtp::DEFAULT_MTP_MIN_ACCEPT);
    assert!(ServeConfig { mtp_min_accept: 0.0, ..ServeConfig::default() }.validate().is_ok());
    assert!(ServeConfig { mtp_min_accept: 0.12, ..ServeConfig::default() }.validate().is_ok());
    assert!(ServeConfig { mtp_min_accept: 1.0, ..ServeConfig::default() }.validate().is_ok());
    for bad in [-0.01f32, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = ServeConfig { mtp_min_accept: bad, ..ServeConfig::default() }
            .validate()
            .unwrap_err();
        assert!(
            matches!(err, crate::Error::InvalidArgument(ref m) if m == "--mtp-min-accept must be in [0, 1]"),
            "expected pinned InvalidArgument for {bad}, got {err:?}"
        );
    }

    let cfg = parse_router_config_json(
        r#"{
            "defaults": { "mtp_min_accept": 0.25 },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "mtp_min_accept": 0.5 }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.models[0].serve.mtp_min_accept, 0.25);
    assert_eq!(cfg.models[1].serve.mtp_min_accept, 0.5);

    for bad_json in ["-0.1", "1.5", "\"0.5\"", "true"] {
        let text = format!(
            r#"{{ "models": [ {{ "alias": "a", "path": "/tmp/a.gguf", "mtp_min_accept": {bad_json} }} ] }}"#
        );
        let err = parse_router_config_json(&text).unwrap_err();
        assert!(matches!(err, crate::Error::InvalidArgument(_)), "{bad_json}: {err:?}");
    }

    let err = check_models_config_cli_flags(["--mtp-min-accept"]).unwrap_err().to_string();
    assert!(
        err.contains("--mtp-min-accept (set \"mtp_min_accept\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
}

#[test]
fn pruned_head_flag() {
    use crate::mtp::PrunedDraftHeadMode;

    // Default is off and no explicit table path.
    let def = ServeConfig::default();
    assert_eq!(def.pruned_draft_head, PrunedDraftHeadMode::Off);
    assert_eq!(def.pruned_draft_head_table, None);

    // Valid flag values.
    assert_eq!(parse_pruned_draft_head("off").unwrap(), PrunedDraftHeadMode::Off);
    assert_eq!(parse_pruned_draft_head("256").unwrap(), PrunedDraftHeadMode::Blocks256);
    assert_eq!(parse_pruned_draft_head("512").unwrap(), PrunedDraftHeadMode::Blocks512);
    assert_eq!(parse_pruned_draft_head("auto").unwrap(), PrunedDraftHeadMode::Auto);

    // Invalid flag values refuse with the exact pinned string.
    for val in ["", "0", "128", "384", "1024", "on", "true", "AUTO", "256 "] {
        let err = parse_pruned_draft_head(val).unwrap_err();
        let want = format!("serve: --pruned-draft-head must be off, 256, 512, or auto, got \"{val}\"");
        assert!(
            matches!(err, Error::InvalidArgument(ref m) if m == &want),
            "val={val:?}: expected {want:?}, got {err:?}"
        );
    }

    // Router JSON defaults + per-model overrides + table path.
    let cfg = parse_router_config_json(
        r#"{
            "defaults": { "pruned_draft_head": "auto" },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "pruned_draft_head": "256", "pruned_draft_head_table": "/tmp/freq.bin" },
                { "alias": "c", "path": "/tmp/c.gguf", "pruned_draft_head": 512 }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.models[0].serve.pruned_draft_head, PrunedDraftHeadMode::Auto);
    assert_eq!(cfg.models[0].serve.pruned_draft_head_table, None);
    assert_eq!(cfg.models[1].serve.pruned_draft_head, PrunedDraftHeadMode::Blocks256);
    assert_eq!(cfg.models[1].serve.pruned_draft_head_table, Some(PathBuf::from("/tmp/freq.bin")));
    assert_eq!(cfg.models[2].serve.pruned_draft_head, PrunedDraftHeadMode::Blocks512);

    // Invalid JSON value refuses with exact pinned string.
    let bad = r#"{ "models": [ { "alias": "a", "path": "/tmp/a.gguf", "pruned_draft_head": "128" } ] }"#;
    let err = parse_router_config_json(bad).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "serve: --pruned-draft-head must be off, 256, 512, or auto, got \"128\""),
        "{err:?}"
    );

    // Models-config CLI refusal maps both flags to their JSON keys.
    let err = check_models_config_cli_flags(["--pruned-draft-head", "--pruned-draft-head-table"])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("--pruned-draft-head (set \"pruned_draft_head\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
    assert!(
        err.contains("--pruned-draft-head-table (set \"pruned_draft_head_table\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
}

#[test]
fn rewind_ring_config() {
    let def = ServeConfig::default();
    assert_eq!(def.rewind_slots, None);
    assert_eq!(def.rewind_budget_mib, None);
    assert_eq!(def.effective_rewind_slots(), 4);
    assert_eq!(def.effective_rewind_budget_mib(), 512);
    assert!(def.validate().is_ok());

    for ok in [0, 1, 4, 16] {
        assert!(ServeConfig { rewind_slots: Some(ok), ..ServeConfig::default() }.validate().is_ok());
    }
    let err = ServeConfig { rewind_slots: Some(17), ..ServeConfig::default() }.validate().unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == "--rewind-slots must be in 0..=16"), "{err:?}");

    let cfg = parse_router_config_json(
        r#"{
            "defaults": { "rewind_slots": 2, "rewind_budget_mib": 256 },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "rewind_slots": 8, "rewind_budget_mib": 1024 }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.models[0].serve.rewind_slots, Some(2));
    assert_eq!(cfg.models[0].serve.rewind_budget_mib, Some(256));
    assert_eq!(cfg.models[1].serve.rewind_slots, Some(8));
    assert_eq!(cfg.models[1].serve.rewind_budget_mib, Some(1024));

    let bad = r#"{ "models": [ { "alias": "a", "path": "/tmp/a.gguf", "rewind_slots": 17 } ] }"#;
    let err = parse_router_config_json(bad).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == "--rewind-slots must be in 0..=16"), "{err:?}");

    let err = check_models_config_cli_flags(["--rewind-slots", "--rewind-budget-mib"]).unwrap_err().to_string();
    assert!(
        err.contains("--rewind-slots (set \"rewind_slots\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
    assert!(
        err.contains("--rewind-budget-mib (set \"rewind_budget_mib\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
}

#[test]
fn no_tune_profile_flag_and_json_config() {
    assert!(!ServeConfig::default().no_tune_profile);
    let cfg = parse_router_config_json(
        r#"{
            "defaults": { "no_tune_profile": true },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "no_tune_profile": false }
            ]
        }"#,
    )
    .unwrap();
    assert!(cfg.models[0].serve.no_tune_profile);
    assert!(!cfg.models[1].serve.no_tune_profile);
    let err = check_models_config_cli_flags(["--no-tune-profile"]).unwrap_err().to_string();
    assert!(
        err.contains("--no-tune-profile (set \"no_tune_profile\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
}

#[test]
fn wsp_allow_routed_experts_requires_wsp_patch_and_cli_rejection() {
    let bad = r#"{ "models": [ { "alias": "a", "path": "/tmp/a", "wsp_allow_routed_experts": true } ] }"#;
    let err = parse_router_config_json(bad).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m.contains("\"wsp_allow_routed_experts\" requires \"wsp_patch\"")),
        "{err:?}"
    );

    let ok = parse_router_config_json(
        r#"{
            "defaults": { "wsp_allow_routed_experts": true },
            "models": [
                { "alias": "a", "path": "/tmp/a", "wsp_patch": "/tmp/edits.json" },
                { "alias": "b", "path": "/tmp/b" }
            ]
        }"#,
    )
    .unwrap();
    assert!(ok.models[0].wsp_allow_routed_experts);
    assert!(!ok.models[1].wsp_allow_routed_experts);

    let err = check_models_config_cli_flags(["--allow-routed-experts"]).unwrap_err().to_string();
    assert!(
        err.contains("--allow-routed-experts (set \"wsp_allow_routed_experts\" in the file, per model or under \"defaults\")"),
        "{err}"
    );
}

#[test]
fn models_config_refuses_mtp_with_draft_model() {
    // Per-model `"mtp_draft_k" (> 0)` + `"draft_model"` fails closed with exact pinned string.
    let bad = r#"{
        "models": [
            { "alias": "a", "path": "/tmp/a.gguf" },
            { "alias": "b", "path": "/tmp/b.gguf", "mtp_draft_k": 2, "draft_model": "/tmp/d.gguf" }
        ]
    }"#;
    let err = parse_router_config_json(bad).unwrap_err();
    assert_eq!(
        err,
        Error::InvalidArgument(
            "models[1]: \"mtp_draft_k\" (> 0) cannot be combined with \"draft_model\" (choose one speculative decoder)".into()
        )
    );

    // Inherited from `"defaults"` also fails closed.
    let bad_def = r#"{
        "defaults": { "mtp_draft_k": 1 },
        "models": [ { "alias": "a", "path": "/tmp/a.gguf", "draft_model": "/tmp/d.gguf" } ]
    }"#;
    let err = parse_router_config_json(bad_def).unwrap_err();
    assert_eq!(
        err,
        Error::InvalidArgument(
            "models[0]: \"mtp_draft_k\" (> 0) cannot be combined with \"draft_model\" (choose one speculative decoder)".into()
        )
    );

    // `"mtp_draft_k": 0` or omitted `"mtp_draft_k"` with `"draft_model"` stays valid.
    let ok = parse_router_config_json(
        r#"{
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf", "mtp_draft_k": 0, "draft_model": "/tmp/d.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "draft_model": "/tmp/d.gguf" }
            ]
        }"#,
    )
    .unwrap();
    assert_eq!(ok.models[0].serve.mtp_draft_k, Some(0));
    assert_eq!(ok.models[1].serve.mtp_draft_k, None);

    // `models.json` `"profile"` strictly rejects legacy `tune` aliases.
    for legacy in ["latency", "balanced", "throughput"] {
        let j = format!(r#"{{ "models": [ {{ "alias": "a", "path": "/tmp/a.gguf", "profile": "{legacy}" }} ] }}"#);
        let err = parse_router_config_json(&j).unwrap_err();
        assert_eq!(
            err,
            Error::InvalidArgument(format!(
                "unknown --profile {legacy:?} (expected auto, interactive, code, desktop, team, or batch)"
            ))
        );
    }

    // `--models-config` CLI check refuses `--draft-k` and `--mem-budget`.
    let err = check_models_config_cli_flags(["--draft-k", "--mem-budget"]).unwrap_err().to_string();
    assert!(err.contains("--draft-k (no --models-config equivalent)"), "{err}");
    assert!(err.contains(r#"--mem-budget (set "mem_budget" in the file, per model or under "defaults")"#), "{err}");
}

#[test]
fn wsp_scale_validation_orphan_defaults_and_cli_rejection() {
    // 1. Valid defaults inheritance: inherited scales apply to model with .safetensors wsp_patch
    //    and reset to None on sibling model without wsp_patch.
    let ok = parse_router_config_json(
        r#"{
            "defaults": { "wsp_scale": 0.5, "wsp_loop_scale": 0.25 },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "wsp_patch": "/tmp/edit.safetensors", "wsp_mtp_scale": 0.75 }
            ]
        }"#,
    )
    .unwrap();
    assert!(!ok.models[0].wsp_scales.is_any_set());
    assert_eq!(ok.models[1].wsp_scales.scale, Some(0.5));
    assert_eq!(ok.models[1].wsp_scales.loop_scale, Some(0.25));
    assert_eq!(ok.models[1].wsp_scales.coda_scale, None);
    assert_eq!(ok.models[1].wsp_scales.mtp_scale, Some(0.75));

    // 2. Own wsp_*scale without wsp_patch refuses with exact pinned string.
    let want_orphan = "models[0]: \"wsp_scale\" / \"wsp_loop_scale\" / \"wsp_coda_scale\" / \"wsp_mtp_scale\" require \"wsp_patch\"";
    for field in ["wsp_scale", "wsp_loop_scale", "wsp_coda_scale", "wsp_mtp_scale"] {
        let j = format!(r#"{{ "models": [ {{ "alias": "a", "path": "/tmp/a.gguf", "{field}": 0.5 }} ] }}"#);
        let err = parse_router_config_json(&j).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(ref m) if m == want_orphan), "{field}: {err:?}");
    }

    // 3. Scale paired with JSON wsp_patch refuses with exact pinned string.
    let j_json = r#"{ "models": [ { "alias": "a", "path": "/tmp/a.gguf", "wsp_patch": "/tmp/edits.json", "wsp_scale": 0.5 } ] }"#;
    let err = parse_router_config_json(j_json).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == crate::wsp::WSP_SCALES_REQUIRE_SAFETENSORS_ERR),
        "{err:?}"
    );

    // 4. Non-finite scale refuses with exact pinned string.
    let j_nan = r#"{ "models": [ { "alias": "a", "path": "/tmp/a.gguf", "wsp_patch": "/tmp/e.safetensors", "wsp_coda_scale": "NaN" } ] }"#;
    let err = parse_router_config_json(j_nan).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "serve: --wsp-coda-scale must be finite, got \"NaN\""),
        "{err:?}"
    );

    // 5. CLI `--models-config` parity maps all 4 scale flags.
    let err = check_models_config_cli_flags([
        "--wsp-scale",
        "--wsp-loop-scale",
        "--wsp-coda-scale",
        "--wsp-mtp-scale",
    ])
    .unwrap_err()
    .to_string();
    for want in [
        "--wsp-scale (set \"wsp_scale\"",
        "--wsp-loop-scale (set \"wsp_loop_scale\"",
        "--wsp-coda-scale (set \"wsp_coda_scale\"",
        "--wsp-mtp-scale (set \"wsp_mtp_scale\"",
    ] {
        assert!(err.contains(want), "{want} missing in {err}");
    }
}

#[test]
fn sidecar_models_json_preserves_draft_head_and_budget() {
    let file = parse_router_config_json(r#"{
        "defaults": {"spec_max_ctx": 131072, "spec_max_slots": 2},
        "models": [{"path": "target.gguf", "draft_head": "draft.gguf", "mtp_draft_k": 0}]
    }"#).unwrap();
    let cfg = &file.models[0].serve;
    assert_eq!(cfg.draft_head.as_deref(), Some(std::path::Path::new("draft.gguf")));
    assert_eq!((cfg.spec.max_ctx, cfg.spec.max_slots), (131072, 2));
    let err = parse_router_config_json(r#"{"models":[{"path":"target","draft_head":"sidecar","mtp_draft_k":2}]}"#).unwrap_err();
    assert_eq!(err, Error::InvalidArgument("models[0]: \"draft_head\" cannot be combined with \"mtp_draft_k\" (> 0) or \"draft_model\"".into()));
}

#[test]
fn mtp_model_json_config_mutexes_and_cli_parity() {
    // Valid per-model "mtp_model" sets ServeConfig::mtp_model and SPEC_K override.
    let ok = parse_router_config_json(r#"{
        "models": [
            {"alias": "nc", "path": "/m/trunk.gguf", "mtp_model": "/m/mtp.gguf"},
            {"alias": "nc2", "path": "/m/trunk2.gguf", "mtp_model": "/m/mtp2.gguf", "mtp_draft_k": 2},
            {"alias": "plain", "path": "/m/plain.gguf"}
        ]
    }"#).unwrap();
    assert_eq!(ok.models[0].serve.mtp_model.as_deref(), Some(std::path::Path::new("/m/mtp.gguf")));
    assert!(ok.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::SPEC_K));
    assert_eq!(ok.models[0].serve.mtp_draft_k, None);
    assert_eq!(ok.models[1].serve.mtp_model.as_deref(), Some(std::path::Path::new("/m/mtp2.gguf")));
    assert_eq!(ok.models[1].serve.mtp_draft_k, Some(2));
    assert_eq!(ok.models[2].serve.mtp_model, None);

    // Refused under "defaults".
    let err = parse_router_config_json(r#"{
        "defaults": {"mtp_model": "/m/mtp.gguf"},
        "models": [{"path": "/m/trunk.gguf"}]
    }"#).unwrap_err();
    assert_eq!(
        err,
        Error::InvalidArgument("\"mtp_model\" is a per-model field: set it on each model, not under \"defaults\"".into())
    );

    // Empty / non-string "mtp_model".
    let err_empty = parse_router_config_json(r#"{"models":[{"path":"/m/t.gguf","mtp_model":""}]}"#).unwrap_err();
    assert_eq!(err_empty, Error::InvalidArgument("models[0]: \"mtp_model\" must not be empty".into()));
    let err_type = parse_router_config_json(r#"{"models":[{"path":"/m/t.gguf","mtp_model":123}]}"#).unwrap_err();
    assert_eq!(err_type, Error::InvalidArgument("\"mtp_model\" must be a string".into()));

    // Per-model mutexes (both inline and inherited from "defaults").
    let want_conflict = r#"models[0]: "mtp_model" cannot be combined with "mtp_draft_k": 0, "lora", "draft_model", or "draft_head""#;
    for raw in [
        r#"{"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf","mtp_draft_k":0}]}"#,
        r#"{"defaults":{"mtp_draft_k":0},"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf"}]}"#,
        r#"{"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf","lora":["/a"]}]}"#,
        r#"{"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf","draft_model":"/d.gguf"}]}"#,
        r#"{"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf","draft_head":"/h.gguf"}]}"#,
    ] {
        let err = parse_router_config_json(raw).unwrap_err();
        assert_eq!(err, Error::InvalidArgument(want_conflict.into()), "{raw}");
    }

    // "embeddings": true + "mtp_model" (inline and via defaults).
    let want_emb = r#"models[0]: "embeddings" cannot be combined with "mtp_model""#;
    for raw in [
        r#"{"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf","embeddings":true}]}"#,
        r#"{"defaults":{"embeddings":true},"models":[{"path":"/m/t.gguf","mtp_model":"/m/m.gguf"}]}"#,
    ] {
        let err = parse_router_config_json(raw).unwrap_err();
        assert_eq!(err, Error::InvalidArgument(want_emb.into()), "{raw}");
    }

    // CLI `--models-config` flag refusal points to models[].mtp_model.
    let cli_err = check_models_config_cli_flags(["--mtp-model"]).unwrap_err().to_string();
    assert!(cli_err.contains("--mtp-model (set \"models[].mtp_model\" in the file)"), "{cli_err}");

    // tune_profile.json spec_k=0 must not clobber mtp_draft_k when mtp_model set SPEC_K override.
    let mut cfg = ok.models[0].serve.clone();
    let knobs = crate::preflight::autotune::TunedServeKnobs { spec_k: Some(0), ..Default::default() };
    let caps = super::super::profile::ServeModelCapabilities { has_mtp: true, ..Default::default() };
    let applied = super::super::profile::apply_tuned_serve_knobs(&mut cfg, &knobs, Default::default(), caps);
    assert!(applied.is_empty(), "SPEC_K override must block spec_k=0 clobber: {applied:?}");
    assert_eq!(cfg.mtp_draft_k, None);
}

#[test]
fn paged_kv_models_config_matrix() {
    // Valid exact GPU and CPU configs (both per-model and inherited via defaults), dense + tq4 + tq-k8v4.
    let ok = parse_router_config_json(r#"{
        "defaults": {"paged_kv": true, "exact": true},
        "models": [
            {"alias": "dense", "path": "/m/a.gguf"},
            {"alias": "tq4", "path": "/m/b.gguf", "kv_quant": "tq4", "kv_tq4_protect_boundaries": false},
            {"alias": "k8v4", "path": "/m/c.gguf", "kv_quant": "tq-k8v4"},
            {"alias": "cpu_m", "path": "/m/d.gguf", "cpu": true},
            {"alias": "off", "path": "/m/e.gguf", "paged_kv": false, "exact": false}
        ]
    }"#).unwrap();
    assert!(ok.models[0].serve.paged_kv);
    assert!(ok.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::PAGED_KV));
    assert_eq!(ok.models[1].serve.kv_config.quant, Some(crate::kvcache::KvQuant::Tq4));
    assert!(!ok.models[1].serve.kv_config.tq4_protect_boundaries);
    assert!(ok.models[1].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::TQ4_BOUNDARIES));
    assert_eq!(ok.models[2].serve.kv_config.quant, Some(crate::kvcache::KvQuant::TqK8V4));
    assert!(ok.models[3].serve.paged_kv);
    assert_eq!((ok.models[3].device, ok.models[3].exec_mode), (Device::Cpu, ExecMode::Exact));
    assert!(!ok.models[4].serve.paged_kv);

    let cpu_ok = parse_router_config_json(r#"{"models":[{"path":"/m/d.gguf","paged_kv":true,"cpu":true}]}"#).unwrap();
    assert!(cpu_ok.models[0].serve.paged_kv);
    assert_eq!((cpu_ok.models[0].device, cpu_ok.models[0].exec_mode), (Device::Cpu, ExecMode::Exact));

    // Fast-tier default GPU `paged_kv: true` without `exact: true` is accepted.
    let fast_ok = parse_router_config_json(r#"{"models":[{"path":"/m/a.gguf","paged_kv":true}]}"#).unwrap();
    assert!(fast_ok.models[0].serve.paged_kv);
    assert_eq!(fast_ok.models[0].exec_mode, ExecMode::Fast);
    let sparse_ok = parse_router_config_json(r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"kv_quant":"tq-k3v2","kv_sparse_top_k":32}]}"#).unwrap();
    assert_eq!(sparse_ok.models[0].serve.kv_config.dyadic_sparse.unwrap().top_k, 32);

    for (fields, want) in [
        (r#""kv_quant":"tq4","kv_dtype":"f32""#, "sealed KV requires --kv-dtype bf16, f16 or default"),
        (r#""kv_quant":"tq4","kv_tq4_protect_boundaries":false"#, "--[no-]kv-tq4-protect-boundaries applies only to legacy tq4/tq-k8v4"),
        (r#""kv_sparse_top_k":8"#, "--paged-kv with --kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2"),
        (r#""kv_quant":"tq4","kv_sparse_top_k":8,"cpu":true"#, "--paged-kv with --kv-sparse-top-k requires --fast on GPU"),
        (r#""kv_quant":"tq-k4v2","exact":true"#, "--paged-kv with sealed KV quantization requires --fast on GPU"),
        (r#""kv_quant":"tq-k4v2","cpu":true"#, "--paged-kv with sealed KV quantization requires --fast on GPU"),
        (r#""kv_quant":"tq-k3v2","exact":true"#, "--paged-kv with sealed KV quantization requires --fast on GPU"),
        (r#""kv_quant":"tq-k3v2","cpu":true"#, "--paged-kv with sealed KV quantization requires --fast on GPU"),
    ] {
        let raw = format!(r#"{{"models":[{{"path":"/m/a.gguf","paged_kv":true,{fields}}}]}}"#);
        let err = parse_router_config_json(&raw).expect_err("invalid paged model config");
        assert!(err.to_string().contains(want), "{fields}: {err}");
    }

    // Explicit `attn: "flash"` with `paged_kv: true` is accepted for both Fast and Exact modes.
    for raw in [
        r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"attn":"flash"}]}"#,
        r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"attn":"flash"}]}"#,
    ] {
        let parsed = parse_router_config_json(raw).expect("paged_kv + attn flash must parse");
        assert!(parsed.models[0].serve.paged_kv, "{raw}");
        assert_eq!(parsed.models[0].attn_impl, AttnImpl::Flash, "{raw}");
        assert!(parsed.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN), "{raw}");
    }

    // Every incompatible models.json combination fails closed with its pinned refusal string.
    for (raw, want) in [
        (
            r#"{"models":[{"path":"/m/d.gguf","paged_kv":true,"exact":false,"cpu":true}]}"#,
            "cpu execution requires exact mode (cannot combine cpu: true with exact: false)",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"kv_quant":"q8"}]}"#,
            "--paged-kv supports only --kv-quant none, tq4, tq-k8v4, tq-k4v2, or tq-k3v2",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"kv_quant":"auto"}]}"#,
            "--paged-kv supports only --kv-quant none, tq4, tq-k8v4, tq-k4v2, or tq-k3v2",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"kv_window":128}]}"#,
            "--paged-kv cannot be combined with --kv-window or --kv-sinks",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"kv_quant":"tq4","kv_sparse_top_k":16}]}"#,
            "--paged-kv with --kv-sparse-top-k requires --fast on GPU",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"embeddings":true}]}"#,
            "--embeddings cannot be combined with --paged-kv",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"draft_model":"/m/d.gguf"}]}"#,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"draft_head":"/m/h.gguf"}]}"#,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"mtp_draft_k":2}]}"#,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"mtp_model":"/m/mtp.gguf"}]}"#,
            "--paged-kv cannot be combined with --draft-model, --draft-head, --spec-ngram, or --mtp K > 0",
        ),
        (
            r#"{"models":[{"path":"/m/a.gguf","paged_kv":true,"exact":true,"mmproj":"/m/mm.gguf"}]}"#,
            "--paged-kv cannot be combined with --mmproj (non-causal vision/audio spans are not supported)",
        ),
    ] {
        let err = parse_router_config_json(raw).unwrap_err();
        assert_eq!(err, Error::InvalidArgument(want.into()), "{raw}");
    }

    // Direct `validate_paged_kv_config` coverage for CLI-only persist / low-mem flags.
    for (mut c, low_mem, want) in [
        (
            ServeConfig { paged_kv: true, ..Default::default() },
            true,
            "--paged-kv cannot be combined with --low-mem",
        ),
        (
            {
                let mut s = ServeConfig { paged_kv: true, ..Default::default() };
                s.persist.context_shift = true;
                s
            },
            false,
            "--paged-kv cannot be combined with --context-shift",
        ),
        (
            {
                let mut s = ServeConfig { paged_kv: true, ..Default::default() };
                s.persist.slot_save_path = Some("/tmp/s".into());
                s
            },
            false,
            "--paged-kv cannot be combined with --slot-save-path or --cache-disk",
        ),
        (
            {
                let mut s = ServeConfig { paged_kv: true, ..Default::default() };
                s.persist.cache_disk = Some("/tmp/c".into());
                s
            },
            false,
            "--paged-kv cannot be combined with --slot-save-path or --cache-disk",
        ),
    ] {
        c.paged_kv = true;
        let err = validate_paged_kv_config(&c, AttnImpl::Exact, ExecMode::Exact, Device::Gpu, false, low_mem, false)
            .unwrap_err();
        assert_eq!(err, Error::InvalidArgument(want.into()));
    }

    // CLI `--models-config` refuses `--paged-kv` with the exact JSON field hint.
    let cli_err = check_models_config_cli_flags(["--paged-kv"]).unwrap_err().to_string();
    assert!(
        cli_err.contains("--paged-kv (set \"paged_kv\" in the file, per model or under \"defaults\")"),
        "{cli_err}"
    );

    // `apply_tuned_serve_knobs` is a no-op when `paged_kv == true`.
    let mut cfg = ok.models[0].serve.clone();
    cfg.slots = 2;
    let knobs = crate::preflight::autotune::TunedServeKnobs {
        slots: Some(8),
        prefill_chunk: Some(512),
        kv_quant: Some(crate::preflight::autotune::KvChoice::Tq4),
        ..Default::default()
    };
    let applied = super::super::profile::apply_tuned_serve_knobs(
        &mut cfg,
        &knobs,
        Default::default(),
        Default::default(),
    );
    assert!(applied.is_empty(), "paged_kv must bypass tuned serve knobs: {applied:?}");
    assert_eq!(cfg.slots, 2);
}

#[test]
fn models_config_attn_auto_clears_override_and_preserves_paged_kv_refusal() {
    let loaded = parse_router_config_json(r#"{
        "defaults": {"attn": "flash"},
        "models": [
            {"path": "/m/explicit-flash.gguf"},
            {"path": "/m/reset-auto.gguf", "attn": "auto"},
            {"path": "/m/paged-auto.gguf", "paged_kv": true, "attn": "auto"},
            {"path": "/m/explicit-exact.gguf", "attn": "exact"}
        ]
    }"#).unwrap();
    assert_eq!(loaded.models[0].attn_impl, AttnImpl::Flash);
    assert!(loaded.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN));
    assert_eq!(loaded.models[1].attn_impl, AttnImpl::Exact);
    assert!(!loaded.models[1].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN));
    assert_eq!(loaded.models[2].attn_impl, AttnImpl::Exact);
    assert!(loaded.models[2].serve.paged_kv);
    assert!(!loaded.models[2].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN));
    assert_eq!(loaded.models[3].attn_impl, AttnImpl::Exact);
    assert!(loaded.models[3].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN));

    let omitted = parse_router_config_json(r#"{"models": [{"path": "/m/default.gguf"}]}"#).unwrap();
    assert!(!omitted.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN));
    assert_eq!(omitted.models[0].exec_mode, ExecMode::Fast);

    let paged_flash = parse_router_config_json(
        r#"{"models": [{"path": "/m/ok.gguf", "paged_kv": true, "attn": "flash"}]}"#,
    ).unwrap();
    assert!(paged_flash.models[0].serve.paged_kv);
    assert_eq!(paged_flash.models[0].attn_impl, AttnImpl::Flash);
    assert!(paged_flash.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::ATTN));
    let bad = parse_router_config_json(r#"{"models": [{"path": "/m/bad.gguf", "attn": "bogus"}]}"#).unwrap_err();
    assert!(matches!(bad, Error::InvalidArgument(ref m) if m.contains("invalid attn")));
}
#[test]
fn router_merges_cpu_and_exact_before_normalization() {
    for (defaults, model, device, mode) in [
        ("{}", "", Device::Gpu, ExecMode::Fast),
        (r#"{"cpu":true}"#, "", Device::Cpu, ExecMode::Exact),
        (r#"{"cpu":true}"#, r#","cpu":false"#, Device::Gpu, ExecMode::Fast),
        (r#"{"cpu":true,"exact":true}"#, r#","cpu":false"#, Device::Gpu, ExecMode::Exact),
        (r#"{"cpu":true,"exact":true}"#, r#","cpu":false,"exact":false"#, Device::Gpu, ExecMode::Fast),
        (r#"{"cpu":true,"exact":false}"#, r#","exact":true"#, Device::Cpu, ExecMode::Exact),
    ] {
        let json = format!(r#"{{"defaults":{defaults},"models":[{{"path":"demo.gguf"{model}}}]}}"#);
        let cfg = parse_router_config_json(&json).unwrap_or_else(|err| panic!("{json}: {err}"));
        assert_eq!((cfg.models[0].device, cfg.models[0].exec_mode), (device, mode), "{json}");
    }
}
