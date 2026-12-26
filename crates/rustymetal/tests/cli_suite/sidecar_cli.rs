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

#[test]
fn sidecar_cli_mtp_model_syntax_mutexes_and_parent_acceptance() {
    let conflict = "--mtp-model cannot be combined with --no-mtp/--mtp 0, --adapter, or --draft-model";
    let dup = "duplicate --mtp-model: specify at most one MTP sidecar";
    let needs_val = "--mtp-model needs a value";
    for sub in ["serve", "generate"] {
        // Bare / empty / = empty -> exit 2.
        for args in [vec!["--mtp-model"], vec!["--mtp-model", ""], vec!["--mtp-model="]] {
            let mut argv = vec![sub];
            if args.len() > 1 || args[0].contains('=') {
                argv.extend(args);
                argv.extend(if sub == "serve" { &["/tmp/target.gguf"][..] } else { &["/tmp/target.gguf", "hi"][..] });
            } else {
                argv.extend(args);
            }
            let (code, _, stderr) = run_code(&argv);
            assert_eq!(code, Some(2), "{argv:?}: {stderr}");
            assert!(stderr.contains(needs_val), "{argv:?}: {stderr}");
        }
        // Duplicate (--mtp-model space and = parity) -> exit 2.
        for args in [
            &["--mtp-model", "a.gguf", "--mtp-model", "b.gguf"][..],
            &["--mtp-model=a.gguf", "--mtp-model=b.gguf"][..],
        ] {
            let mut argv = vec![sub];
            argv.extend(args);
            argv.extend(if sub == "serve" { &["/tmp/target.gguf"][..] } else { &["/tmp/target.gguf", "hi"][..] });
            let (code, _, stderr) = run_code(&argv);
            assert_eq!(code, Some(2), "{argv:?}: {stderr}");
            assert!(stderr.contains(dup), "{argv:?}: {stderr}");
        }
        // Mutexes -> exit 2 with pinned C.
        let mut cases: Vec<Vec<&str>> = vec![
            vec!["--mtp-model", "a.gguf", "--no-mtp"],
            vec!["--mtp-model=a.gguf", "--mtp", "0"],
            vec!["--mtp-model", "a.gguf", "--mtp=0"],
            vec!["--mtp-model", "a.gguf", "--adapter", "ad"],
            vec!["--mtp-model", "a.gguf", "--lora", "ad"],
            vec!["--mtp-model", "a.gguf", "--draft-model", "d.gguf"],
            vec!["--mtp-model", "a.gguf", "-md", "d.gguf"],
            vec!["--mtp-model", "a.gguf", "--model-draft", "d.gguf"],
            vec!["--mtp-model", "a.gguf", "--draft-head", "h.gguf"],
        ];
        if sub == "serve" {
            cases.push(vec!["--mtp-model", "a.gguf", "--lora-scaled", "ad:0.5"]);
            cases.push(vec!["--mtp-model", "a.gguf", "--lora-init-without-apply"]);
        } else {
            cases.push(vec!["--mtp-model", "a.gguf", "--fuse-adapter", "ad"]);
        }
        for args in cases {
            let mut argv = vec![sub];
            argv.extend(args);
            argv.extend(if sub == "serve" { &["/tmp/target.gguf"][..] } else { &["/tmp/target.gguf", "hi"][..] });
            let (code, _, stderr) = run_code(&argv);
            assert_eq!(code, Some(2), "{argv:?}: {stderr}");
            assert!(stderr.contains(conflict), "{argv:?}: {stderr}");
        }
    }

    // serve --embeddings + --mtp-model -> exit 2.
    let (code, _, stderr) = run_code(&["serve", "--embeddings", "--mtp-model", "a.gguf", "/tmp/t.gguf"]);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("--embeddings cannot be combined with --mtp-model"), "{stderr}");

    // serve -m ALIAS=PATH and multi -m + --mtp-model -> Err (exit 1; main() prints Debug).
    let want_multi = r#"--mtp-model is not supported with -m ALIAS=PATH or several -m models (set \"mtp_model\" per model in a --models-config file)"#;
    for argv in [
        vec!["serve", "-m", "a=/tmp/a.gguf", "--mtp-model", "m.gguf"],
        vec!["serve", "-m", "/tmp/a.gguf", "-m", "/tmp/b.gguf", "--mtp-model=m.gguf"],
    ] {
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(1), "{argv:?}: {stderr}");
        assert!(stderr.contains(want_multi), "{argv:?}: {stderr}");
    }

    // serve --models-config + CLI --mtp-model -> Err (exit 1; main() prints Debug).
    let tmp = crate::TmpPath::dir("mtp-cli-cfg", "root");
    let cfg_path = tmp.join("models.json");
    std::fs::write(&cfg_path, r#"{"models":[{"path":"/tmp/t.gguf"}]}"#).unwrap();
    let (code, _, stderr) = run_code(&["serve", "--models-config", cfg_path.to_str().unwrap(), "--mtp-model", "m.gguf"]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains(r#"refusing --mtp-model (set \"models[].mtp_model\" in the file)"#), "{stderr}");

    // Active MTP parent acceptance: serve accepts --mtp-min-accept / --pruned-draft-head / --spec-max-ctx;
    // generate accepts --mtp-min-accept and still rejects --draft-k / --draft-max / --draft-p-min.
    let missing = "/nonexistent/mtp-target.gguf";
    for extra in [
        &["--mtp-min-accept", "0.2"][..],
        &["--pruned-draft-head", "auto"][..],
        &["--spec-max-ctx", "65536"][..],
    ] {
        let mut argv = vec!["serve", "--mtp-model", "/nonexistent/sidecar.gguf"];
        argv.extend(extra);
        argv.push(missing);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!(code, Some(1), "{argv:?}: {stderr}");
        assert!(stderr.contains(missing), "{argv:?}: {stderr}");
    }
    let (code, _, stderr) = run_code(&["generate", "--mtp-model", "/nonexistent/sidecar.gguf", "--mtp-min-accept", "0.2", missing, "hi"]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(stderr.contains(missing), "{stderr}");
    for (child, expected) in [
        (&["--draft-k", "4"][..], "--draft-k / --draft-max requires --draft-head or --draft-model in generate"),
        (&["--draft-max", "4"][..], "--draft-k / --draft-max requires --draft-head or --draft-model in generate"),
        (&["--draft-p-min", "0.5"][..], "--draft-p-min requires --draft-head in generate"),
    ] {
        let mut argv = vec!["generate", "--mtp-model", "/nonexistent/sidecar.gguf"];
        argv.extend(child);
        argv.extend([missing, "hi"]);
        let (code, _, stderr) = run_code(&argv);
        assert_eq!((code, stderr.trim()), (Some(2), expected), "{argv:?}");
    }

    // daemon start --dry-run passes --mtp-model through unchanged.
    let model = tmp.join("target");
    crate::write_tiny_model(&model);
    let (code, stdout, stderr) = run_code(&[
        "daemon", "start", "--dry-run", model.to_str().unwrap(), "--", "--mtp-model", "/tmp/mtp.gguf", "--mtp", "2",
    ]);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.contains("--mtp-model") && stdout.contains("/tmp/mtp.gguf"), "{stdout}");
}

#[test]
fn sidecar_cli_mtp_model_header_prechecks() {
    use rustymetal::gguf::{GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};

    let tmp = crate::TmpPath::dir("mtp-cli-precheck", "root");
    let write_gguf = |name: &str, md: Vec<(String, Value)>, tensors: Vec<(&str, Vec<usize>)>| {
        let p = tmp.join(name);
        let mut bytes = Vec::new();
        let specs: Vec<TensorSpec> = tensors
            .iter()
            .map(|(n, dims)| TensorSpec { name: (*n).into(), ty: GgmlType::F32, dims: dims.clone() })
            .collect();
        let mut w = GgufWriter::new(&mut bytes, &md, specs).unwrap();
        for (_, dims) in &tensors {
            let n: usize = dims.iter().product();
            w.write_tensor(&vec![0u8; n * 4]).unwrap();
        }
        w.finish().unwrap();
        std::fs::write(&p, &bytes).unwrap();
        p
    };

    let sf_dir = tmp.join("sf_model");
    crate::write_tiny_model(&sf_dir);
    let enc_dir = tmp.join("bert_enc");
    std::fs::create_dir_all(&enc_dir).unwrap();
    std::fs::write(enc_dir.join("config.json"), r#"{"model_type":"bert"}"#).unwrap();
    let llama_gguf = write_gguf(
        "llama.gguf",
        vec![("general.architecture".into(), Value::String("llama".into()))],
        vec![],
    );
    let draft_head_gguf = write_gguf(
        "draft_head.gguf",
        vec![("general.architecture".into(), Value::String("rustymetal.draft_head".into()))],
        vec![],
    );
    let dual_nc_gguf = write_gguf(
        "nc_inline.gguf",
        vec![
            ("general.architecture".into(), Value::String("nemochonk".into())),
            ("nemochonk.block_count".into(), Value::U32(6)),
            ("nemochonk.nextn_predict_layers".into(), Value::U32(1)),
        ],
        vec![("blk.5.nextn.enorm.weight", vec![4])],
    );
    let dummy_sidecar = tmp.join("dummy_sidecar.gguf");
    std::fs::write(&dummy_sidecar, b"not-used-before-trunk-fail").unwrap();

    for sub in ["serve", "generate"] {
        let run_case = |trunk: &std::path::Path, sidecar: &std::path::Path, eq: bool| {
            let flag = if eq { format!("--mtp-model={}", sidecar.display()) } else { "--mtp-model".into() };
            let mut argv: Vec<String> = vec![sub.into(), flag];
            if !eq {
                argv.push(sidecar.to_string_lossy().into());
            }
            argv.push(trunk.to_string_lossy().into());
            if sub == "generate" {
                argv.push("hi".into());
            }
            let refs: Vec<&str> = argv.iter().map(String::as_str).collect();
            run_code(&refs)
        };
        for eq in [false, true] {
            let (c1, _, e1) = run_case(&enc_dir, &dummy_sidecar, eq);
            assert_eq!((c1, e1.trim()), (Some(2), "--mtp-model does not apply to a bidirectional encoder model"), "{sub} eq={eq}");

            let (c2, _, e2) = run_case(&sf_dir, &dummy_sidecar, eq);
            assert_eq!((c2, e2.trim()), (Some(2), "--mtp-model is only supported for NemoChonk GGUF checkpoints"), "{sub} eq={eq}");

            let (c3, _, e3) = run_case(&llama_gguf, &dummy_sidecar, eq);
            assert_eq!((c3, e3.trim()), (Some(2), "--mtp-model is only supported for NemoChonk GGUF checkpoints"), "{sub} eq={eq}");

            let (c4, _, e4) = run_case(&dual_nc_gguf, &draft_head_gguf, eq);
            assert_eq!(
                (c4, e4.trim()),
                (Some(2), "--mtp-model expects a NemoChonk MTP GGUF, not a rustymetal.draft_head sidecar (use --draft-head)"),
                "{sub} eq={eq}"
            );

            let (c5, _, e5) = run_case(&dual_nc_gguf, &dummy_sidecar, eq);
            assert_eq!(
                (c5, e5.trim()),
                (Some(2), "nemochonk: inline blk.5 MTP and --mtp-model sidecar are mutually exclusive"),
                "{sub} eq={eq}"
            );
        }
    }
}
