#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::gguf_writer::{Md, T, build as build_gguf};
use super::{MISSING, TmpPath, run_code, write_tiny_model};
use rustymetal::gguf::GgmlType;
use rustymetal::mtp::PrunedDraftHeadMode;
use rustymetal::preflight::autotune::TunedServeKnobs;
use rustymetal::serve::config::ExplicitServeOverrides;
use rustymetal::serve::fuse_adapter::{
    precheck_fuse_adapter_dir, precheck_fuse_base_path, validate_router_fuse_startup,
};
use rustymetal::serve::profile::{
    ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs,
};
use rustymetal::serve::{
    ServeConfig, check_models_config_cli_flags, parse_router_config_json,
};
use rustymetal::wsp::{
    DiscoverRegion, EditModule, LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata,
    LowRankEditTarget, LowRankEditV1, save_lowrank_edit_v1_atomic,
};
use rustymetal::{Array, Device, Error, safetensors};
use std::collections::BTreeMap;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;

fn write_valid_peft_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":["q_proj"]}"#;
    std::fs::write(dir.join("adapter_config.json"), cfg).unwrap();
    let a = Array::from_slice(&[0.1f32; 2 * 32], &[2, 32], Device::Cpu).unwrap();
    let b = Array::from_slice(&[0.2f32; 32 * 2], &[32, 2], Device::Cpu).unwrap();
    safetensors::save(
        dir.join("adapter_model.safetensors"),
        &[
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", &a),
            ("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", &b),
        ],
        &[],
    )
    .unwrap();
}

fn write_lowrank_wsp(path: &Path) {
    let mut targets = BTreeMap::new();
    targets.insert("layer0.self_attn.o_proj".into(), DiscoverRegion::Loop);
    let edit = LowRankEditV1 {
        meta: LowRankEditMetadata {
            format: LOWRANK_EDIT_FORMAT_VERSION.into(),
            w0_sha256: "a".repeat(64),
            rank: 2,
            targets,
            model_arch: "glm_loop".into(),
            exec_mode: "exact".into(),
            harmful_sha256: "b".repeat(64),
            benign_sha256: "c".repeat(64),
            tokenizer_sha256: "d".repeat(64),
        },
        targets: vec![LowRankEditTarget {
            name: "layer0.self_attn.o_proj".into(),
            layer: 0,
            module: EditModule::AttnOut,
            region: DiscoverRegion::Loop,
            out_features: 32,
            in_features: 32,
            rank: 2,
            p_f32: vec![0.1; 64],
            q_f32: vec![0.1; 64],
        }],
    };
    save_lowrank_edit_v1_atomic(path, &edit, &[]).unwrap();
}

fn write_bert_encoder_dir(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"architectures":["BertModel"],"model_type":"bert","hidden_size":32,"num_hidden_layers":1,"num_attention_heads":2,"intermediate_size":64,"vocab_size":64}"#,
    )
    .unwrap();
}

fn write_quant_gguf(path: &Path) {
    let bytes = build_gguf(
        &[
            ("general.architecture", Md::Str("llama".into())),
            ("llama.block_count", Md::U32(1)),
            ("llama.embedding_length", Md::U32(32)),
            ("llama.attention.head_count", Md::U32(2)),
        ],
        &[T {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![32, 2],
            ty: GgmlType::Q4_0,
            data: vec![0u8; 18 * 2],
        }],
        32,
    );
    std::fs::write(path, bytes).unwrap();
}

fn write_dense_gguf(path: &Path) {
    let bytes = build_gguf(
        &[
            ("general.architecture", Md::Str("llama".into())),
            ("llama.block_count", Md::U32(1)),
            ("llama.embedding_length", Md::U32(32)),
            ("llama.attention.head_count", Md::U32(2)),
        ],
        &[T {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![32, 2],
            ty: GgmlType::F16,
            data: vec![0u8; 32 * 2 * 2],
        }],
        32,
    );
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn help_equals_parity_and_syntax() {
    let (code, out, err) = run_code(&["serve", "--help"]);
    assert_eq!(code, Some(0), "`rustymetal serve --help` failed: {err}");
    assert!(out.contains("--fuse-adapter DIR"), "serve --help missing --fuse-adapter DIR: {out}");

    for (args, expected) in [
        (vec!["serve", "--fuse-adapter"], "--fuse-adapter needs a value"),
        (vec!["serve", "--fuse-adapter=", MISSING], "--fuse-adapter needs a value"),
        (vec!["serve", "--fuse-adapter", "", MISSING], "--fuse-adapter needs a value"),
        (
            vec!["serve", "--fuse-adapter", "/tmp/a", "--fuse-adapter", "/tmp/b", MISSING],
            "duplicate --fuse-adapter: specify at most one adapter to fuse",
        ),
        (
            vec!["serve", "--fuse-adapter=/tmp/a", "--fuse-adapter=/tmp/b", MISSING],
            "duplicate --fuse-adapter: specify at most one adapter to fuse",
        ),
    ] {
        let (c, o, e) = run_code(&args);
        assert_eq!(c, Some(2), "{args:?}: expected exit 2, got {c:?}, err={e}");
        assert!(o.is_empty(), "{args:?}: expected empty stdout, got {o:?}");
        assert!(e.contains(expected), "{args:?}: expected {expected:?}, got {e:?}");
    }
}

#[test]
fn cli_conflicts_exit_2() {
    let tmp = TmpPath::dir("fuse-cli-conflicts", "case");
    let ad = tmp.join("ad");
    write_valid_peft_dir(&ad);
    let ad_s = ad.to_str().unwrap();
    let ad_eq = format!("--fuse-adapter={ad_s}");
    let lr = tmp.join("lowrank.safetensors");
    write_lowrank_wsp(&lr);
    let lr_s = lr.to_str().unwrap();

    let lora_err = "--fuse-adapter cannot be combined with --lora, --adapter, --lora-scaled, or --lora-init-without-apply (fuse merges one adapter into the weights at load); drop one of them";
    let mtp_err = "--mtp cannot be combined with --fuse-adapter (MTP decoding does not run with a LoRA adapter); drop one of them";
    let mtp_model_err = "--mtp-model cannot be combined with --no-mtp/--mtp 0, --adapter, or --draft-model";
    let extent_err = "--extent cannot be combined with --fuse-adapter in Slice 1";
    let f32_err = "--fuse-adapter cannot be combined with --f32-residual (LoRA merge is not supported on --f32-residual models)";

    for (args, want_code, want_err) in [
        (vec!["serve", "--fuse-adapter", ad_s, "--lora", "/tmp/x", MISSING], 2, lora_err),
        (vec!["serve", &ad_eq, "--adapter", "/tmp/x", MISSING], 2, lora_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--lora-scaled", "/tmp/x:0.5", MISSING], 2, lora_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--lora-init-without-apply", MISSING], 2, lora_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--mtp", MISSING], 2, mtp_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--mtp=2", MISSING], 2, mtp_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--mtp-model", "/tmp/mtp.gguf", MISSING], 2, mtp_model_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--extent", "/tmp/e.extent.gguf", MISSING], 2, extent_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--mount-staging", "/tmp/s", "--slots", "1", MISSING], 2, extent_err),
        (vec!["serve", "--fuse-adapter", ad_s, "--f32-residual", MISSING], 2, f32_err),
        (
            vec!["serve", "--fuse-adapter", ad_s, "--autotune", MISSING],
            2,
            "--fuse-adapter cannot be combined with --autotune or --recalibrate",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "--recalibrate", MISSING],
            2,
            "--fuse-adapter cannot be combined with --autotune or --recalibrate",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "--draft-head", "/tmp/h.gguf", MISSING],
            2,
            "--fuse-adapter cannot be combined with --draft-head",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "--offload", "moe", MISSING],
            2,
            "--fuse-adapter cannot be combined with --offload moe (streaming offload is incompatible with dense adapter fusion)",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "--offload", "layer", MISSING],
            2,
            "--fuse-adapter cannot be combined with --offload layer (streaming offload is incompatible with dense adapter fusion)",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "--wsp-patch", lr_s, MISSING],
            2,
            "serve: wsp-lowrank-edit-v1 --wsp-patch cannot be combined with --fuse-adapter in this build",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "-m", "a=/tmp/m1.gguf"],
            1,
            "--fuse-adapter is not supported with -m ALIAS=PATH or several -m models (set \\\"fuse_adapter\\\" per model in a --models-config file)",
        ),
        (
            vec!["serve", "--fuse-adapter", ad_s, "-m", "/tmp/m1.gguf", "-m", "/tmp/m2.gguf"],
            1,
            "--fuse-adapter is not supported with -m ALIAS=PATH or several -m models (set \\\"fuse_adapter\\\" per model in a --models-config file)",
        ),
    ] {
        let (c, o, e) = run_code(&args);
        assert_eq!(c, Some(want_code), "{args:?}: expected exit {want_code}, got {c:?}, err={e}");
        assert!(o.is_empty(), "{args:?}: expected empty stdout, got {o:?}");
        assert!(e.contains(want_err), "{args:?}: expected {want_err:?}, got {e:?}");
    }

    // Allowed: --no-mtp and --mtp=0 must pass CLI conflict validation and proceed to model open.
    for extra in ["--no-mtp", "--mtp=0"] {
        let (c, o, e) = run_code(&["serve", "--fuse-adapter", ad_s, extra, "--port", "0", MISSING]);
        assert_ne!(c, Some(0), "missing model must fail");
        assert!(o.is_empty(), "expected empty stdout, got {o:?}");
        assert!(!e.contains("--mtp cannot be combined"), "{extra} should be allowed: {e}");
        assert!(!e.contains("--fuse-adapter:"), "{extra} should pass adapter check: {e}");
    }
}

#[test]
fn models_config_matrix() {
    let tmp = TmpPath::dir("fuse-models-config", "case");
    let lr = tmp.join("lowrank.safetensors");
    write_lowrank_wsp(&lr);

    // 1. Refused under "defaults".
    let err = parse_router_config_json(
        r#"{"defaults":{"fuse_adapter":"/tmp/ad"},"models":[{"path":"/tmp/m"}]}"#,
    )
    .unwrap_err();
    assert_eq!(
        err,
        Error::InvalidArgument(
            "\"fuse_adapter\" is a per-model field: set it on each model, not under \"defaults\"".into()
        )
    );

    // 2. Empty & non-string refused.
    assert_eq!(
        parse_router_config_json(r#"{"models":[{"path":"/tmp/m","fuse_adapter":""}]}"#).unwrap_err(),
        Error::InvalidArgument("models[0]: \"fuse_adapter\" must not be empty".into())
    );
    assert_eq!(
        parse_router_config_json(r#"{"models":[{"path":"/tmp/m","fuse_adapter":42}]}"#).unwrap_err(),
        Error::InvalidArgument("\"fuse_adapter\" must be a string".into())
    );

    // 3. Same-model mutexes (inline and inherited via defaults).
    for (raw, want) in [
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","lora":["/b"]}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "lora""#,
        ),
        (
            r#"{"defaults":{"lora":["/b"]},"models":[{"path":"/tmp/m","fuse_adapter":"/a"}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "lora""#,
        ),
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","mtp_draft_k":2}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "mtp_draft_k" (> 0) or "mtp_model""#,
        ),
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","mtp_model":"/tmp/mtp.gguf"}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "mtp_draft_k" (> 0) or "mtp_model""#,
        ),
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","f32_residual":true}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "f32_residual""#,
        ),
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","draft_head":"/tmp/h.gguf"}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "draft_head""#,
        ),
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","autotune":true}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "autotune" or "recalibrate""#,
        ),
        (
            r#"{"models":[{"path":"/tmp/m","fuse_adapter":"/a","recalibrate":true}]}"#.to_string(),
            r#"models[0]: "fuse_adapter" cannot be combined with "autotune" or "recalibrate""#,
        ),
        (
            format!(
                r#"{{"models":[{{"path":"/tmp/m","fuse_adapter":"/a","wsp_patch":"{}"}}]}}"#,
                lr.display()
            ),
            "serve: wsp-lowrank-edit-v1 --wsp-patch cannot be combined with --fuse-adapter in this build",
        ),
    ] {
        let e = parse_router_config_json(&raw).unwrap_err();
        assert_eq!(e, Error::InvalidArgument(want.into()), "{raw}");
    }

    // 4. Cross-model fuse_adapter + lora coexistence & mtp_draft_k: 0 allowed; SPEC_K set.
    let loaded = parse_router_config_json(
        r#"{"models":[
            {"alias":"fused","path":"/tmp/m1","fuse_adapter":"/tmp/ad1","mtp_draft_k":0},
            {"alias":"rt","path":"/tmp/m2","lora":["/tmp/ad2"]}
        ]}"#,
    )
    .unwrap();
    assert_eq!(loaded.models[0].serve.fuse_adapter.as_deref(), Some(Path::new("/tmp/ad1")));
    assert!(loaded.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::SPEC_K));
    assert!(loaded.models[1].serve.fuse_adapter.is_none());
    assert_eq!(loaded.models[1].serve.lora.len(), 1);

    // 5. CLI --models-config + --fuse-adapter refused with models[].fuse_adapter hint.
    let cli_err = check_models_config_cli_flags(["--fuse-adapter"]).unwrap_err().to_string();
    assert!(
        cli_err.contains("refusing --fuse-adapter (set \"models[].fuse_adapter\" in the file)"),
        "{cli_err}"
    );
    let mc = tmp.join("models.json");
    std::fs::write(&mc, r#"{"models":[{"path":"/tmp/m"}]}"#).unwrap();
    let (c, o, e) = run_code(&["serve", "--models-config", mc.to_str().unwrap(), "--fuse-adapter", "/tmp/ad"]);
    assert_eq!(c, Some(2), "{e}");
    assert!(o.is_empty());
    assert!(
        e.contains(r#"refusing --fuse-adapter (set "models[].fuse_adapter" in the file)"#),
        "{e}"
    );
}

#[test]
fn preload_hygiene_encoder_and_quant() {
    let tmp = TmpPath::dir("fuse-preload-hygiene", "case");
    let valid_ad = tmp.join("valid_ad");
    write_valid_peft_dir(&valid_ad);
    precheck_fuse_adapter_dir(&valid_ad).unwrap();

    // 1. Regular file (.gguf) refused with GGUF hint.
    let gguf_ad = tmp.join("adapter.gguf");
    std::fs::write(&gguf_ad, b"GGUF").unwrap();
    let err = precheck_fuse_adapter_dir(&gguf_ad).unwrap_err();
    assert_eq!(
        err,
        Error::InvalidArgument(format!(
            "--fuse-adapter expects a PEFT adapter directory (adapter_config.json + adapter_model.safetensors), got file '{}' (use --lora for GGUF LoRA files)",
            gguf_ad.display()
        ))
    );

    // 2. Symlink directory refused.
    let sym_dir = tmp.join("sym_ad");
    symlink(&valid_ad, &sym_dir).unwrap();
    assert_eq!(
        precheck_fuse_adapter_dir(&sym_dir).unwrap_err(),
        Error::InvalidArgument(format!("--fuse-adapter: refusing symlink or non-directory '{}'", sym_dir.display()))
    );

    // 3. Symlink files inside adapter dir refused.
    let sym_cfg_dir = tmp.join("sym_cfg_dir");
    std::fs::create_dir_all(&sym_cfg_dir).unwrap();
    symlink(valid_ad.join("adapter_config.json"), sym_cfg_dir.join("adapter_config.json")).unwrap();
    std::fs::copy(valid_ad.join("adapter_model.safetensors"), sym_cfg_dir.join("adapter_model.safetensors")).unwrap();
    assert_eq!(
        precheck_fuse_adapter_dir(&sym_cfg_dir).unwrap_err(),
        Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-regular file '{}'",
            sym_cfg_dir.join("adapter_config.json").display()
        ))
    );

    let sym_wt_dir = tmp.join("sym_wt_dir");
    std::fs::create_dir_all(&sym_wt_dir).unwrap();
    std::fs::copy(valid_ad.join("adapter_config.json"), sym_wt_dir.join("adapter_config.json")).unwrap();
    symlink(valid_ad.join("adapter_model.safetensors"), sym_wt_dir.join("adapter_model.safetensors")).unwrap();
    assert_eq!(
        precheck_fuse_adapter_dir(&sym_wt_dir).unwrap_err(),
        Error::InvalidArgument(format!(
            "--fuse-adapter: refusing symlink or non-regular file '{}'",
            sym_wt_dir.join("adapter_model.safetensors").display()
        ))
    );

    // 4. Missing required files refused.
    let missing_cfg = tmp.join("missing_cfg");
    std::fs::create_dir_all(&missing_cfg).unwrap();
    assert_eq!(
        precheck_fuse_adapter_dir(&missing_cfg).unwrap_err(),
        Error::InvalidArgument(format!("--fuse-adapter: missing adapter_config.json in '{}'", missing_cfg.display()))
    );
    let missing_wt = tmp.join("missing_wt");
    std::fs::create_dir_all(&missing_wt).unwrap();
    std::fs::write(missing_wt.join("adapter_config.json"), "{}").unwrap();
    assert_eq!(
        precheck_fuse_adapter_dir(&missing_wt).unwrap_err(),
        Error::InvalidArgument(format!("--fuse-adapter: missing adapter_model.safetensors in '{}'", missing_wt.display()))
    );

    // 5. Corrupt adapter_config.json and corrupt adapter_model.safetensors refused pre-load.
    let bad_json = tmp.join("bad_json");
    std::fs::create_dir_all(&bad_json).unwrap();
    std::fs::write(bad_json.join("adapter_config.json"), "{not-json").unwrap();
    std::fs::copy(valid_ad.join("adapter_model.safetensors"), bad_json.join("adapter_model.safetensors")).unwrap();
    assert!(matches!(precheck_fuse_adapter_dir(&bad_json), Err(Error::Format(_))));

    let bad_st = tmp.join("bad_st");
    std::fs::create_dir_all(&bad_st).unwrap();
    std::fs::write(bad_st.join("adapter_config.json"), "{}").unwrap();
    std::fs::write(bad_st.join("adapter_model.safetensors"), b"short").unwrap();
    assert!(matches!(precheck_fuse_adapter_dir(&bad_st), Err(Error::Format(_))));

    // 6. Bidirectional encoder refused pre-load (CLI exit 2, empty stdout).
    let enc_dir = tmp.join("bert_enc");
    write_bert_encoder_dir(&enc_dir);
    assert_eq!(
        precheck_fuse_base_path(&enc_dir).unwrap_err(),
        Error::InvalidArgument("--fuse-adapter does not apply to a bidirectional encoder model".into())
    );
    let (c, o, e) = run_code(&["serve", "--port", "0", "--fuse-adapter", valid_ad.to_str().unwrap(), enc_dir.to_str().unwrap()]);
    assert_eq!(c, Some(2), "encoder must exit 2: {e}");
    assert!(o.is_empty());
    assert!(e.contains("--fuse-adapter does not apply to a bidirectional encoder model"), "{e}");

    // 7. Quantized HF dirs (quantization_config & hf_quant_config.json) refused pre-load (exit 2).
    let qhf = tmp.join("quant_hf");
    std::fs::create_dir_all(&qhf).unwrap();
    std::fs::write(
        qhf.join("config.json"),
        r#"{"model_type":"qwen3","quantization":{"group_size":64,"bits":4}}"#,
    )
    .unwrap();
    assert!(matches!(
        precheck_fuse_base_path(&qhf),
        Err(Error::Unsupported(m)) if m.starts_with("LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model (")
    ));
    let (c, o, e) = run_code(&["serve", "--port", "0", "--fuse-adapter", valid_ad.to_str().unwrap(), qhf.to_str().unwrap()]);
    assert_eq!(c, Some(2), "quant HF must exit 2: {e}");
    assert!(o.is_empty());
    assert!(e.contains("LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ("), "{e}");

    let qhf2 = tmp.join("quant_hf_file");
    std::fs::create_dir_all(&qhf2).unwrap();
    std::fs::write(qhf2.join("hf_quant_config.json"), "{}").unwrap();
    assert!(matches!(precheck_fuse_base_path(&qhf2), Err(Error::Unsupported(_))));

    // 8. Quantized GGUF refused header-only; dense F16 GGUF allowed.
    let qgguf = tmp.join("quant.gguf");
    write_quant_gguf(&qgguf);
    let (c, o, e) = run_code(&["serve", "--port", "0", "--fuse-adapter", valid_ad.to_str().unwrap(), qgguf.to_str().unwrap()]);
    assert_eq!(c, Some(2), "quant GGUF must exit 2: {e}");
    assert!(o.is_empty());
    assert!(e.contains("LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ("), "{e}");

    let dgguf = tmp.join("dense.gguf");
    write_dense_gguf(&dgguf);
    precheck_fuse_base_path(&dgguf).unwrap();

    // 9. Router startup refuses invalid preload:false entry (CLI exit 2).
    let mc = tmp.join("bad_router.json");
    std::fs::write(
        &mc,
        format!(
            r#"{{"models":[{{"alias":"lazy","path":"{}","preload":false,"fuse_adapter":"{}"}}]}}"#,
            qgguf.display(),
            valid_ad.display()
        ),
    )
    .unwrap();
    let loaded = parse_router_config_json(&std::fs::read_to_string(&mc).unwrap()).unwrap();
    assert!(matches!(validate_router_fuse_startup(&loaded.models), Err(Error::Unsupported(_))));
    let (c, o, e) = run_code(&["serve", "--models-config", mc.to_str().unwrap()]);
    assert_eq!(c, Some(2), "router preload:false bad fuse_adapter must exit 2: {e}");
    assert!(o.is_empty());
    assert!(e.contains("LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ("), "{e}");
}

#[test]
fn daemon_passthrough_and_tune_spec_k() {
    let tmp = TmpPath::dir("fuse-daemon-tune", "case");
    let xdg = tmp.join("xdg");
    let model_dir = tmp.join("model");
    write_tiny_model(&model_dir);
    let ad = tmp.join("ad");
    write_valid_peft_dir(&ad);
    let model_s = model_dir.to_str().unwrap();
    let ad_s = ad.to_str().unwrap();

    // 1. daemon start --dry-run passes both `--fuse-adapter DIR` and `--fuse-adapter=DIR`.
    for extra in [vec!["--fuse-adapter", ad_s], vec![&format!("--fuse-adapter={ad_s}")]] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
        cmd.env("XDG_CONFIG_HOME", &xdg)
            .env("XDG_STATE_HOME", &xdg)
            .env("XDG_CACHE_HOME", &xdg)
            .args(["daemon", "start", "--dry-run", model_s, "--"])
            .args(&extra);
        let out = cmd.output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "daemon start --dry-run {extra:?} failed: stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("--fuse-adapter"), "missing --fuse-adapter in dry-run: {stdout}");
        assert!(stdout.contains(ad_s), "missing adapter path in dry-run: {stdout}");
    }

    // 2. apply_tuned_serve_knobs blocks spec_k and pruned_draft_head when fuse_adapter.is_some().
    let mut cfg = ServeConfig {
        fuse_adapter: Some(ad.clone()),
        ..Default::default()
    };
    let knobs = TunedServeKnobs {
        spec_k: Some(3),
        pruned_draft_head: Some("256"),
        ..Default::default()
    };
    let caps = ServeModelCapabilities {
        has_mtp: true,
        has_rmvf_table: true,
        requires_single_slot: false,
        supports_tq4_kv: true,
    };
    let applied = apply_tuned_serve_knobs(&mut cfg, &knobs, ExplicitServeFlags::default(), caps);
    assert!(cfg.mtp_draft_k.is_none(), "fuse_adapter must block tuned spec_k: {applied:?}");
    assert_eq!(cfg.pruned_draft_head, PrunedDraftHeadMode::Off, "fuse_adapter must block pruned_draft_head");
    assert!(!applied.iter().any(|k| k.starts_with("spec_k=") || k.starts_with("pruned_draft_head=")), "{applied:?}");

    // 3. ServeModelCapabilities::for_model reports has_mtp=false when fuse_adapter.is_some().
    let model = rustymetal::nn::LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let derived = ServeModelCapabilities::for_model(&model, &model_dir, &cfg);
    assert!(!derived.has_mtp);
}
