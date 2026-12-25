use super::run_code;

#[test]
fn sidecar_cli_refuses_conflicts_and_orphan_speculative_controls() {
    for sub in ["serve", "generate"] {
        for (args, message) in [
            (
                &["--draft-head", "draft", "--mtp", "2"][..],
                "--draft-head cannot be combined with --mtp K > 0 or --draft-model",
            ),
            (
                &["--draft-head", "draft", "--draft-model", "other"][..],
                "--draft-head cannot be combined with --mtp K > 0 or --draft-model",
            ),
            (
                &["--spec-max-ctx", "65536"][..],
                "--spec-max-ctx requires --draft-head, --draft-model or --mtp K > 0",
            ),
            (
                &["--draft-max", "4"][..],
                "--draft-max requires --draft-head, --draft-model or --mtp K > 0",
            ),
            (
                &["--draft-p-min", "0.5"][..],
                "--draft-p-min requires --draft-head, --draft-model or --mtp K > 0",
            ),
            (
                &["--mtp-min-accept", "0.2"][..],
                "--mtp-min-accept requires --draft-head, --draft-model or --mtp K > 0",
            ),
            (
                &["--pruned-draft-head", "auto"][..],
                "--pruned-draft-head requires --draft-head, --draft-model or --mtp K > 0",
            ),
        ] {
            let mut argv = vec![sub];
            argv.extend(args);
            argv.extend(if sub == "serve" {
                &["/tmp/target"][..]
            } else {
                &["/tmp/target", "hi"][..]
            });
            let (code, _, stderr) = run_code(&argv);
            assert_eq!(code, Some(2), "{argv:?}: {stderr}");
            assert!(stderr.contains(message), "{argv:?}: {stderr}");
        }
    }
}

#[test]
fn sidecar_cli_wsp_additive_adapter_parity_and_saved_head_refusal() -> rustymetal::Result<()> {
    use crate::{TmpPath, write_tiny_model};
    use rustymetal::lora::{LoraAdapter, LoraConfig};
    use rustymetal::nn::LlamaModel;
    use rustymetal::wsp::{EditOp, WeightEditSession, detach_mapped_float_wsp_targets};
    use rustymetal::{Array, Device};

    let tmp = TmpPath::dir("sidecar-cli", "artifacts");
    let model_dir = tmp.join("target");
    write_tiny_model(&model_dir);
    let model = model_dir.to_str().unwrap();
    let fixture = tmp.join("data.jsonl");
    std::fs::write(&fixture, "{\"text\":\"abcdabcdabcdabcd\"}\n").unwrap();
    let draft_path = tmp.join("draft");
    let draft = draft_path.to_str().unwrap();
    let (code, _, stderr) = run_code(&[
        "draft-train",
        "--cpu",
        "--model",
        model,
        "--data",
        fixture.to_str().unwrap(),
        "--out",
        draft,
        "--steps",
        "2",
        "--top-k",
        "4",
        "--shortlist-k",
        "16",
        "--lr",
        "0.0003",
        "--quant-out",
        "bf16",
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(stderr.matches("grad_norm=").count(), 2, "{stderr}");

    let mut target = LlamaModel::load(&model_dir, Device::Cpu)?;
    detach_mapped_float_wsp_targets(&mut target)?;
    let mut edit = WeightEditSession::new(&target)?;
    edit.apply(
        &mut target,
        &EditOp::ScaleAttentionHead {
            layer: 0,
            head: 0,
            scale: 0.5,
        },
    )?;
    let patch_file = tmp.join("edits.json");
    std::fs::write(&patch_file, edit.edits_json()).unwrap();
    let patch = patch_file.to_str().unwrap();
    let mut additive = LoraAdapter::new(
        &target,
        LoraConfig {
            r: 2,
            ..Default::default()
        },
    )?;
    let mut params = additive.params();
    for b in params.iter_mut().skip(1).step_by(2) {
        *b = Array::scalar(0.125, Device::Cpu)?
            .try_broadcast_to(b.shape())?
            .try_copy()?;
    }
    additive.set_params(params)?;
    let additive_dir = tmp.join("additive");
    additive.save(&additive_dir)?;
    let adapter = additive_dir.to_str().unwrap();
    let base = [
        "generate",
        "--cpu",
        "--raw",
        "--no-mtp",
        "--wsp-patch",
        patch,
        "--adapter",
        adapter,
        "--temp",
        "0",
        model,
        "abc",
        "12",
    ];
    let (code, expected, stderr) = run_code(&base);
    assert_eq!(code, Some(0), "{stderr}");
    let mut argv = vec!["generate", "--draft-head", draft, "--draft-p-min", "0"];
    argv.extend(&base[1..]);
    let (code, actual, stderr) = run_code(&argv);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(actual, expected);

    let saved_dir = tmp.join("saved");
    let saved = LoraAdapter::new(
        &target,
        LoraConfig {
            r: 2,
            modules_to_save: vec!["lm_head".into()],
            ..Default::default()
        },
    )?;
    saved.save(&saved_dir)?;
    let (code, _, stderr) = run_code(&[
        "generate",
        "--cpu",
        "--raw",
        "--draft-head",
        draft,
        "--adapter",
        saved_dir.to_str().unwrap(),
        model,
        "abc",
        "12",
    ]);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("draft head: adapter_saved_digest mismatch"),
        "{stderr}"
    );

    let (code, _, stderr) = run_code(&["generate", "--cpu", "--raw", "--draft-head", model, model, "abc"]);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("--draft-head requires a rustymetal.draft_head sidecar"),
        "{stderr}"
    );
    let (code, actual, stderr) = run_code(&[
        "generate",
        "--cpu",
        "--raw",
        "--wsp-patch",
        patch,
        "--adapter",
        adapter,
        "--temp",
        "0",
        "--draft-model",
        draft,
        "--draft-p-min",
        "0",
        model,
        "abc",
        "12",
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(actual, expected);
    Ok(())
}

#[test]
fn sidecar_daemon_dry_run_preserves_draft_head_passthrough() {
    let tmp = crate::TmpPath::dir("sidecar-daemon", "root");
    let model = tmp.join("target");
    crate::write_tiny_model(&model);
    let (code, stdout, stderr) = run_code(&[
        "daemon",
        "start",
        "--dry-run",
        model.to_str().unwrap(),
        "--",
        "--draft-head",
        "/tmp/draft.gguf",
        "--spec-max-ctx",
        "131072",
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        stdout.contains("--draft-head") && stdout.contains("/tmp/draft.gguf"),
        "{stdout}"
    );
    assert!(
        stdout.contains("--spec-max-ctx") && stdout.contains("131072"),
        "{stdout}"
    );
}

#[test]
fn generate_rejects_unsupported_speculative_children_before_target_load() {
    let tmp = crate::TmpPath::dir("sidecar-cli", "parents");
    let standalone = tmp.join("standalone");
    crate::write_tiny_model(&standalone);
    let standalone = standalone.to_str().unwrap();
    let missing = "/nonexistent/spec-target.gguf";
    let inline = ["--mtp", "2"];
    let draft = ["--draft-model", standalone];
    for (parents, child, expected) in [
        (inline, ["--spec-max-ctx", "65536"], "--spec-max-ctx requires --draft-head in generate"),
        (draft, ["--spec-max-ctx", "65536"], "--spec-max-ctx requires --draft-head in generate"),
        (inline, ["--draft-p-min", "0.75"], "--draft-p-min requires --draft-head in generate"),
        (draft, ["--draft-p-min", "0.75"], "--draft-p-min requires --draft-head in generate"),
        (draft, ["--pruned-draft-head", "auto"], "--pruned-draft-head requires --draft-head in generate"),
        (draft, ["--mtp-min-accept", "0.2"], "--mtp-min-accept requires --draft-head or --mtp K > 0 in generate"),
        (inline, ["--draft-k", "4"], "--draft-k / --draft-max requires --draft-head or --draft-model in generate"),
        (inline, ["--draft-max", "4"], "--draft-k / --draft-max requires --draft-head or --draft-model in generate"),
    ] {
        let mut argv = vec!["generate", "--cpu"];
        argv.extend(parents);
        argv.extend(child);
        argv.extend([missing, "hi"]);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!((code, stderr.trim()), (Some(2), expected), "{argv:?}");
    }
    for child in [["--draft-max", "4"], ["--pruned-draft-head", "off"]] {
        let mut argv = vec!["generate", "--cpu"];
        argv.extend(draft);
        argv.extend(child);
        argv.extend([missing, "hi"]);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(1), "{argv:?}: {stderr}");
        assert!(stderr.contains(missing), "{argv:?}: {stderr}");
    }
}

#[test]
fn explicit_sidecar_and_embedding_refusals_precede_target_load() {
    let tmp = crate::TmpPath::dir("sidecar-cli", "early-load");
    let standalone = tmp.join("standalone");
    crate::write_tiny_model(&standalone);
    let standalone = standalone.to_str().unwrap();
    let missing = "/nonexistent/spec-target.gguf";
    let format_error = "--draft-head requires a rustymetal.draft_head sidecar";
    for (args, expected) in [
        (vec!["generate", "--draft-head", standalone, missing, "hi"], format_error),
        (vec!["serve", "--draft-head", standalone, missing], format_error),
        (vec!["serve", "--embeddings", "--draft-head", standalone, missing],
         "--embeddings cannot be combined with --draft-head"),
        (vec!["serve", "--embeddings", "--draft-model", standalone, missing],
         "--embeddings cannot be combined with --draft-model"),
    ] {
        let (code, _, stderr) = run_code(&args);
        assert_eq!((code, stderr.trim()), (Some(2), expected), "{args:?}");
    }
    let config = tmp.join("models.json");
    let draft = rustymetal::json::json_quote(standalone);
    for (fields, expected) in [
        (format!(r#""draft_head":{draft}"#), format_error),
        (format!(r#""embeddings":true,"draft_head":{draft}"#),
         r#"models[0]: "embeddings" cannot be combined with "draft_head""#),
        (format!(r#""embeddings":true,"draft_model":{draft}"#),
         r#"models[0]: "embeddings" cannot be combined with "draft_model""#),
    ] {
        std::fs::write(&config, format!(
            r#"{{"models":[{{"alias":"test","path":"{missing}","preload":true,{fields}}}]}}"#
        )).unwrap();
        let (code, _, stderr) = run_code(&["serve", "--models-config", config.to_str().unwrap()]);
        assert_eq!((code, stderr.trim()), (Some(2), expected), "{fields}");
    }
}

#[test]
fn draft_train_validates_inputs_and_aliases_before_teacher_load() {
    let tmp = crate::TmpPath::dir("sidecar-cli", "train-early");
    let data = tmp.join("valid.jsonl");
    std::fs::write(&data, "{\"text\":\"abc\"}\n").unwrap();
    let malformed = tmp.join("malformed.jsonl");
    std::fs::write(&malformed, "{\n").unwrap();
    let missing_data = tmp.join("missing.jsonl");
    let patch = tmp.join("edit.json");
    std::fs::write(&patch, "{}").unwrap();
    let out = tmp.join("new-draft");
    let missing = "/nonexistent/spec-target.gguf";
    let data = data.to_str().unwrap();
    let out = out.to_str().unwrap();
    let numeric = "draft-train: expected positive --steps, --top-k and finite positive --lr";
    for (extra, expected) in [
        (vec!["--steps", "0"], numeric),
        (vec!["--top-k", "0"], numeric),
        (vec!["--steps=-1"], r#"draft-train: invalid --steps value "-1""#),
        (vec!["--top-k", "-1"], r#"draft-train: invalid --top-k value "-1""#),
        (vec!["--lr", "NaN"], numeric),
        (vec!["--lr=inf"], numeric),
        (vec!["--lr", "0"], numeric),
        (vec!["--lr=-0.0"], numeric),
        (vec!["--lr", "-1"], numeric),
        (vec!["--cpu=false"], "draft-train: --cpu does not take a value"),
        (vec!["--help=false"], "draft-train: --help does not take a value"),
        (vec!["--allow-routed-experts=false"], "draft-train: --allow-routed-experts does not take a value"),
        (vec!["--out", tmp.to_str().unwrap()], "draft-train: --out already exists:"),
        (vec!["--data", missing_data.to_str().unwrap()], "missing.jsonl"),
        (vec!["--data", malformed.to_str().unwrap()], "malformed.jsonl:1:"),
        (vec!["--wsp-patch", patch.to_str().unwrap()], rustymetal::wsp::WSP_PATCH_UNSUPPORTED_MODEL_ERR),
    ] {
        let mut argv = vec!["draft_train", "-m", missing, "--data", data, "--out", out, "--lora", "adapter"];
        argv.extend(extra);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(2), "{argv:?}: {stderr}");
        assert!(stderr.contains(expected), "{argv:?}: {stderr}");
    }
    assert!(!std::path::Path::new(out).exists());
    let (code, _, stderr) = run_code(&["draft_train", "-m", missing, "--data", data, "--out", out, "--lora", "adapter", "--cpu"]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains(missing), "{stderr}");
}

#[test]
fn models_config_checks_sidecar_combinations_after_merging_defaults() {
    use rustymetal::serve::parse_router_config_json;
    use rustymetal::Error;
    use std::path::Path;

    let config = |fields: &str| {
        format!(
            r#"{{"defaults":{{"embeddings":true,"spec_max_ctx":128}},"models":[
                {{"path":"embed.gguf"}},
                {{"path":"decode.gguf","draft_head":"head.gguf",{fields}}}
            ]}}"#
        )
    };
    for (fields, expected) in [
        (
            r#""spec_max_ctx":0"#,
            r#"models[1]: "embeddings" cannot be combined with "draft_head""#,
        ),
        (
            r#""embeddings":false,"spec_max_ctx":-1"#,
            r#""spec_max_ctx" must be a non-negative integer"#,
        ),
        (
            r#""embeddings":false,"spec_max_ctx":"128""#,
            r#""spec_max_ctx" must be a non-negative integer"#,
        ),
    ] {
        assert!(
            matches!(parse_router_config_json(&config(fields)), Err(Error::InvalidArgument(msg)) if msg == expected),
            "{fields}"
        );
    }
    for (fields, cap) in [
        (r#""embeddings":false,"spec_max_ctx":0"#, 0),
        (r#""embeddings":false,"spec_max_ctx":null"#, 128),
    ] {
        let parsed = parse_router_config_json(&config(fields)).unwrap();
        let [embed, decode] = parsed.models.as_slice() else {
            panic!("expected two model entries");
        };
        assert!(embed.serve.embeddings_only);
        assert!(embed.serve.draft_head.is_none());
        assert_eq!(embed.serve.spec.max_ctx, 128);
        assert!(!decode.serve.embeddings_only);
        assert_eq!(decode.serve.draft_head.as_deref(), Some(Path::new("head.gguf")));
        assert_eq!(decode.serve.spec.max_ctx, cap);
    }
}
