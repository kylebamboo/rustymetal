use crate::{MISSING, TmpPath, run_code, write_tiny_model};
use rustymetal::lora::checkpoint::{
    PreferenceObjective, PreferenceReferenceKind, peek_trainer_state_metadata,
};
use rustymetal::lora::{EMA_STATE_FILE, TRAINER_STATE_FILE};
use std::{fs, path::Path, process::Command};

const GOOD: &str = r#"{"prompt":"a","chosen":"bc","rejected":"d","chosen_weights":[1,0],"rejected_weights":[0.25]}"#;
const WEIGHTED: &str = "--loss=token-weighted";
const APO: &str = "--loss=apo-down";
const WEIGHT_REF: &str =
    "reference-cache and reference-anchor flags are not supported with --loss token-weighted";
const MISMATCH: &str = "preference objective does not match the saved training state";
const BAD_BETA: &str = "--beta must be finite and > 0 after F32 conversion and denormal flushing";
const BAD_GAMMA: &str = "--gamma must be finite and >= 0 after F32 conversion and denormal flushing";

fn refuse(args: &[&str], suffix: &str) {
    let (code, stdout, stderr) = run_code(args);
    assert_eq!(
        (code, stdout.as_str(), stderr.as_str()),
        (Some(2), "", format!("dpo-train: {suffix}\n").as_str()),
        "{args:?}"
    );
}

fn refuse_shadowed_number(base: &[&str], flag: &str, bad: &str, good: &str, suffix: &str) {
    refuse(
        &[base, &[&format!("{flag}={bad}"), flag, good, MISSING]].concat(),
        suffix,
    );
    refuse(
        &[base, &[flag, bad, &format!("{flag}={good}"), MISSING]].concat(),
        suffix,
    );
}

#[test]
fn preference_flags() {
    for cmd in ["dpo-train", "dpo_train", "dpo"] {
        let (code, stdout, stderr) = run_code(&[cmd, "--help"]);
        assert_eq!(code, Some(0), "{stderr}");
        for name in [
            "apo-down",
            "token-weighted",
            "chosen_weights",
            "rejected_weights",
            "--gamma",
        ] {
            assert!(stdout.contains(name), "{cmd} help missing {name}");
        }
        let base = [cmd, "--out", MISSING, MISSING];
        refuse_shadowed_number(&[cmd, "--out", MISSING, APO], "--beta", "NaN", "0.1", BAD_BETA);
        refuse_shadowed_number(&[cmd, "--out", MISSING, WEIGHTED], "--gamma", "typo", "0.5", BAD_GAMMA);
        for (args, suffix) in [
            (
                &["--loss", "no-such-loss"][..],
                "unknown preference --loss \"no-such-loss\" (expected dpo, simpo, orpo, apo-down, token-weighted, cdpo, or vfdpo)",
            ),
            (
                &["--loss=other"][..],
                "unknown preference --loss \"other\" (expected dpo, simpo, orpo, apo-down, token-weighted, cdpo, or vfdpo)",
            ),
            (
                &["--loss", "token-weighted"][..],
                "--loss token-weighted requires --data <file>",
            ),
            (
                &[WEIGHTED, "--lambda=0"][..],
                "--lambda is not valid with --loss token-weighted",
            ),
            (
                &[APO, "--lambda", "0"][..],
                "--lambda is not valid with --loss apo-down",
            ),
            (
                &[APO, "--gamma=0"][..],
                "--gamma is not valid with --loss apo-down",
            ),
            (
                &[APO, "--label-smoothing", "0"][..],
                "--label-smoothing is not supported with --loss apo-down or token-weighted",
            ),
            (
                &[WEIGHTED, "--label-smoothing=0"][..],
                "--label-smoothing is not supported with --loss apo-down or token-weighted",
            ),
            (
                &[APO, "--allow-base-ref", "--ref-from-init-adapter"][..],
                "--allow-base-ref and --ref-from-init-adapter are mutually exclusive",
            ),
            (
                &[APO, "--allow-base-ref"][..],
                "--allow-base-ref requires --init-adapter <dir>",
            ),
            (
                &[APO, "--ref-from-init-adapter"][..],
                "--ref-from-init-adapter requires --init-adapter <dir>",
            ),
            (
                &[APO, "--init-adapter", MISSING][..],
                "--init-adapter with --loss apo-down requires --ref-from-init-adapter (recommended for SFT->DPO) or explicit --allow-base-ref",
            ),
            (
                &[APO, "--no-ref-cache", "--cache-ref-logprobs", MISSING][..],
                "--no-ref-cache cannot be combined with --cache-ref-logprobs",
            ),
            (
                &[
                    APO,
                    "--init-adapter",
                    MISSING,
                    "--ref-from-init-adapter",
                    "--no-ref-cache",
                ][..],
                "--ref-from-init-adapter cannot be combined with --no-ref-cache",
            ),
            (
                &[APO, "--rewrite-ref-logprobs"][..],
                "--rewrite-ref-logprobs requires --cache-ref-logprobs <file>",
            ),
            (
                &[WEIGHTED, "--resume", MISSING, "--init-adapter", MISSING][..],
                "--resume and --init-adapter are mutually exclusive",
            ),
        ] {
            refuse(&[&base[..], args].concat(), suffix);
        }
        for flag in [
            &["--cache-ref-logprobs", MISSING][..],
            &["--rewrite-ref-logprobs"][..],
            &["--no-ref-cache"][..],
            &["--ref-from-init-adapter"][..],
            &["--allow-base-ref"][..],
        ] {
            refuse(&[&base[..], &[WEIGHTED], flag].concat(), WEIGHT_REF);
        }
        for (mode, flag, value, message) in [
            (APO, "--gamma", "NaN", "--gamma is not valid with --loss apo-down"),
            (APO, "--lambda", "typo", "--lambda is not valid with --loss apo-down"),
            (WEIGHTED, "--lambda", "typo", "--lambda is not valid with --loss token-weighted"),
            (APO, "--label-smoothing", "typo", "--label-smoothing is not supported with --loss apo-down or token-weighted"),
            (WEIGHTED, "--label-smoothing", "typo", "--label-smoothing is not supported with --loss apo-down or token-weighted"),
        ] {
            refuse(&[&base[..], &[mode, flag, value]].concat(), message);
            refuse(&[&base[..], &[mode, &format!("{flag}={value}")]].concat(), message);
        }
        for beta in ["0", "-0", "-2", "1e-40", "1e100", "NaN", "Inf"] {
            refuse(
                &[&base[..], &[APO, "--beta", beta]].concat(),
                BAD_BETA,
            );
        }
        for gamma in ["-2", "-1e-30", "1e100", "NaN", "Inf"] {
            let flag = format!("--gamma={gamma}");
            refuse(
                &[&base[..], &[WEIGHTED, &flag]].concat(),
                BAD_GAMMA,
            );
        }
    }
}

pub(super) fn write_streamed_gguf(
    path: &Path, inkling: bool, extra: &[(String, rustymetal::gguf::Value)],
) {
    use rustymetal::gguf::{ArrayValue, GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    let mut tokens = ["<unk>", "Ġ", "Ċ"].map(str::to_owned).to_vec();
    tokens.extend(('a'..='z').map(|c| c.to_string()));
    tokens.extend(["<|im_start|>", "<|im_end|>"].map(str::to_owned));
    let bound = tokens.len() - 1;
    let (arch, vocab) = if inkling { ("inkling2_loop", bound + 8) } else { ("qwen3", bound) };
    let mut types = vec![1; tokens.len()];
    types[0] = 2;
    types[bound - 1..].fill(3);
    let mut meta = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.vocab_size"), Value::U32(vocab as u32)),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(tokens)),
        ),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(Vec::new())),
        ),
    ];
    if inkling {
        meta.push((format!("{arch}.vocab_size_unpadded"), Value::U32(bound as u32)));
    }
    meta.extend_from_slice(extra);
    let spec = TensorSpec {
        name: "token_embd.weight".into(),
        dims: vec![32, vocab],
        ty: GgmlType::F32,
    };
    // The streaming reader validates declared byte extents. This tiny embedding alone
    // cannot load a model because every decoder tensor is absent.
    let mut writer = GgufWriter::new(fs::File::create(path).unwrap(), &meta, vec![spec]).unwrap();
    writer.write_tensor(&vec![0; 32 * vocab * 4]).unwrap();
    writer.finish().unwrap();
}

fn write_hf_projection_only(path: &Path, vocab: usize, inkling: bool) {
    use rustymetal::{Array, Device, safetensors};
    let embed = Array::from_slice(&vec![0.0; vocab * 32], &[vocab, 32], Device::Cpu).unwrap();
    let tensors = if inkling {
        vec![("model.llm.embed.weight", &embed)]
    } else {
        vec![("model.embed_tokens.weight", &embed), ("lm_head.weight", &embed)]
    };
    safetensors::save(path.join("model.safetensors"), &tensors, &[]).unwrap();
}

fn write_hf_short_head(path: &Path, tokenizer: &str) {
    use rustymetal::Device;
    use rustymetal::safetensors::{self, SafeTensors};
    write_tiny_model(path);
    fs::write(path.join("tokenizer.json"), tokenizer).unwrap();
    let single = path.join("model.safetensors");
    let source = SafeTensors::open(&single, Device::Cpu).unwrap();
    let tensors: Vec<_> = source
        .names()
        .map(|name| {
            let name_out = if name.starts_with("model.") {
                format!("language_model.{name}")
            } else {
                name.to_string()
            };
            (name_out, source.get(name).unwrap())
        })
        .collect();
    let refs: Vec<_> = tensors.iter().map(|(name, a)| (name.as_str(), a)).collect();
    let short = source.get("lm_head.weight").unwrap().try_slice(0, 0, 63).unwrap();
    let decoder_shard = "model-00001-of-00002.safetensors";
    let head_shard = "model-00002-of-00002.safetensors";
    let head_name = "language_model.lm_head.weight";
    safetensors::save(path.join(decoder_shard), &refs, &[]).unwrap();
    safetensors::save(path.join(head_shard), &[(head_name, &short)], &[]).unwrap();
    let weight_map = refs
        .iter()
        .map(|(name, _)| format!("{name:?}:{decoder_shard:?}"))
        .chain([format!("{head_name:?}:{head_shard:?}")])
        .collect::<Vec<_>>()
        .join(",");
    fs::write(
        path.join("model.safetensors.index.json"),
        format!(r#"{{"weight_map":{{{weight_map}}}}}"#),
    ).unwrap();
    // The valid index takes precedence over the original, full-width single file.
}

#[test]
fn weighted_data() {
    let work = TmpPath::dir("train-p2-data", "root");
    let hf = work.join("hf");
    let gguf = work.join("bad_weights.gguf");
    write_tiny_model(&hf);
    write_hf_projection_only(&hf, 64, false);
    write_streamed_gguf(&gguf, false, &[]);
    let data = work.join("data.jsonl");
    let path = data.to_str().unwrap();
    let out = work.join("out");
    for model in [&hf, &gguf] {
        for preflight in ["--preflight-only", "--skip-preflight"] {
            let base = [
                "dpo-train",
                "--cpu",
                "--raw",
                preflight,
                "--data",
                path,
                "--out",
                out.to_str().unwrap(),
                model.to_str().unwrap(),
            ];
            for (bad, side) in [
                (GOOD.replace("\"chosen_weights\":[1,0],", ""), "chosen"),
                (GOOD.replace("[1,0]", "false"), "chosen"),
                (GOOD.replace("[1,0]", "[true,0]"), "chosen"),
                (GOOD.replace("[1,0]", "[1]"), "chosen"),
                (GOOD.replace("[1,0]", "[3.4e38,3.4e38]"), "chosen"),
                (GOOD.replace("[1,0]", "[1e100,0]"), "chosen"),
                (GOOD.replace("[1,0]", "[1e-40,-1e-40]"), "chosen"),
                (GOOD.replace("[0.25]", "[-0.25]"), "rejected"),
            ] {
                fs::write(&data, format!("{GOOD}\n\n{bad}\n")).unwrap();
                refuse(
                    &[&base[..], &[WEIGHTED]].concat(),
                    &format!("invalid token weights for pair 2, {side}"),
                );
            }
            fs::write(&data, format!("{GOOD}\n\n{{")).unwrap();
            let error = rustymetal::json::parse("{").unwrap_err();
            refuse(
                &[&base[..], &[WEIGHTED]].concat(),
                &format!("invalid preference data at {path}:3: {error}"),
            );
            fs::write(&data, GOOD.replace("\"rejected\":\"d\"", "\"rejected\":0")).unwrap();
            refuse(
                &[&base[..], &[WEIGHTED]].concat(),
                &format!("invalid preference data at {path}:1: missing string \"rejected\""),
            );
            fs::write(&data, GOOD.replace("[1,0]", "null")).unwrap();
            for mode in ["--loss=dpo", "--loss=simpo", "--loss=orpo", APO] {
                refuse(
                    &[&base[..], &[mode]].concat(),
                    "token weight fields require --loss token-weighted",
                );
            }
        }
        fs::write(&data, GOOD.replace("[1,0]", "[1,-1e-40]")).unwrap();
        let (code, _, err) = run_code(&[
            "dpo-train",
            WEIGHTED,
            "--raw",
            "--skip-preflight",
            "--cpu",
            "--data",
            path,
            "--out",
            out.to_str().unwrap(),
            model.to_str().unwrap(),
        ]);
        assert_eq!(
            code,
            Some(1),
            "{model:?}: valid data must reach loader: {err}"
        );
        assert!(!err.contains("invalid token weights"), "{err}");
    }

    let tok_path = hf.join("tokenizer.json");
    let tok = fs::read_to_string(&tok_path).unwrap();
    // The tokenizer can encode the turn-close at exactly the first excluded head ID.
    let specials = r#""added_tokens":[{"id":65,"content":"<|im_start|>","special":true},{"id":64,"content":"<|im_end|>","special":true}]"#;
    fs::write(
        &tok_path,
        tok.replace(r#""added_tokens":[]"#, specials)
            .replace(r#""<unk>":0"#, r#""Ċ":66,"<unk>":0"#),
    )
    .unwrap();
    let ink_hf = work.join("ink-hf");
    fs::create_dir(&ink_hf).unwrap();
    fs::copy(&tok_path, ink_hf.join("tokenizer.json")).unwrap();
    fs::write(
        ink_hf.join("config.json"),
        r#"{"model_type":"inkling2_loop","text_config":{"model_type":"inkling2_loop_text","vocab_size":80,"unpadded_vocab_size":64}}"#,
    ).unwrap();
    // A Phase A estimate can admit zero-weight rows with a valid header and missing decoder data.
    write_hf_projection_only(&ink_hf, 80, true);
    let ink_gguf = work.join("ink.gguf");
    write_streamed_gguf(&ink_gguf, true, &[]);
    let short_hf = work.join("short-hf");
    let short_specials = r#""added_tokens":[{"id":62,"content":"<|im_start|>","special":true},{"id":63,"content":"<|im_end|>","special":true}]"#;
    let short_tok = tok
        .replace(r#""added_tokens":[]"#, short_specials)
        .replace(r#"" ":1"#, r#""Ċ":1"#)
        .replace(r#","8":62,"9":63"#, "");
    write_hf_short_head(&short_hf, &short_tok);
    let args = ["dpo-train", WEIGHTED, "--cpu", "--data", path, "--out", out.to_str().unwrap()];
    for model in [&hf, &gguf, &ink_hf, &ink_gguf, &short_hf] {
        for preflight in ["--preflight-only", "--skip-preflight"] {
            let args = [&args[..], &[preflight, "--steps=1", model.to_str().unwrap()]].concat();
            fs::write(&data, GOOD).unwrap();
            refuse(&args, "invalid token weights for pair 1, chosen");
            for (chosen, rejected, side) in [
                ("[1,0,1]", "[0.25,0]", "chosen"),
                ("[1,0,0]", "[0.25,1]", "rejected"),
            ] {
                fs::write(&data, GOOD.replace("[1,0]", chosen).replace("[0.25]", rejected)).unwrap();
                refuse(&args, &format!("invalid token weights for pair 1, {side}"));
            }
            fs::write(&data, GOOD.replace("[1,0]", "[1,0,0]").replace("[0.25]", "[0.25,0]")).unwrap();
            let (code, _, err) = run_code(&args);
            let expected = if preflight == "--preflight-only" || model == &short_hf { 0 } else { 1 };
            assert_eq!(code, Some(expected), "{model:?} {preflight}: zero-weight turn-close must pass preference admission: {err}");
        }
    }

    let short_cfg = short_hf.join("config.json");
    let tied_cfg = fs::read_to_string(&short_cfg).unwrap()
        .replace(r#""tie_word_embeddings":false"#, r#""tie_word_embeddings":true"#);
    fs::write(short_cfg, tied_cfg).unwrap();
    fs::write(&data, GOOD.replace("[1,0]", "[1,0,1]").replace("[0.25]", "[0.25,1]")).unwrap();
    let tied = [&args[..], &["--preflight-only", short_hf.to_str().unwrap()]].concat();
    let (code, _, err) = run_code(&tied);
    assert_eq!(code, Some(0), "tied output must use all 64 embedding rows: {err}");

    let merge_tok = tok
        .replace(r#""<unk>":0"#, r#""ab":64,"<unk>":0"#)
        .replace(r#""merges":[]"#, r#""merges":["a b"]"#);
    fs::write(tok_path, merge_tok).unwrap();
    fs::write(&data, GOOD).unwrap();
    let raw = [&args[..], &["--raw", "--skip-preflight", hf.to_str().unwrap()]].concat();
    let (code, stdout, err) = run_code(&raw);
    assert_eq!((code, stdout.as_str()), (Some(2), ""));
    assert!(
        err.starts_with(&format!("dpo-train: invalid preference data at {path}:1: ")),
        "{err}"
    );
    assert!(err.contains("prefix"), "{err}");
}

#[test]
fn objective_resume() {
    let work = TmpPath::dir("train-p2-resume", "root");
    let model = work.join("model");
    let data = work.join("weights.jsonl");
    let plain = work.join("plain.jsonl");
    let out = work.join("weighted");
    let fork = work.join("fork");
    let anchored = work.join("anchored");
    let cache_poison = work.join("blocked-cache");
    fs::write(&cache_poison, b"cache path must stay unopened").unwrap();
    write_tiny_model(&model);
    fs::write(&data, GOOD).unwrap();
    fs::write(&plain, r#"{"prompt":"a","chosen":"bc","rejected":"d"}"#).unwrap();
    let p = data.to_str().unwrap();
    let plain = plain.to_str().unwrap();
    let o = out.to_str().unwrap();
    let f = fork.to_str().unwrap();
    let a = anchored.to_str().unwrap();
    let m = model.to_str().unwrap();
    let run = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(args)
            .env("XDG_CACHE_HOME", &cache_poison)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    };

    run(&[
        "dpo-train",
        WEIGHTED,
        "--beta=3.0",
        "--beta",
        "2.0",
        "--gamma",
        "1.0",
        "--gamma=0.5",
        "--ema-decay=0.75",
        "--raw",
        "--cpu",
        "--skip-preflight",
        "--data",
        p,
        "--steps=3",
        "--max-steps-this-run=2",
        "--save-every=1",
        "--out",
        o,
        m,
    ]);
    let state = peek_trainer_state_metadata(&out).unwrap();
    assert_eq!(state.ema.as_ref().unwrap().updates, 2);
    let saved = state.preference_objective.clone().unwrap();
    assert!(
        matches!(saved, PreferenceObjective::TokenWeighted { beta_bits, gamma_bits, .. }
        if beta_bits == 2f32.to_bits() && gamma_bits == 0.5f32.to_bits())
    );
    assert_eq!(
        peek_trainer_state_metadata(&out.join("checkpoints/step-000001"))
            .unwrap()
            .preference_objective,
        Some(saved.clone())
    );

    let resume_args = [
        "dpo-train",
        "--cpu",
        "--skip-preflight",
        "--data",
        p,
        "--resume",
        o,
        "--out",
        f,
    ];
    refuse_shadowed_number(&resume_args, "--beta", "NaN", "2.0", BAD_BETA);
    refuse_shadowed_number(&resume_args, "--gamma", "typo", "0.5", BAD_GAMMA);
    for flag in ["--loss=dpo", "--beta=3", "--gamma=1"] {
        refuse(&[&resume_args[..], &[flag, MISSING]].concat(), MISMATCH);
    }
    refuse(
        &[&resume_args[..], &["--no-ref-cache", MISSING]].concat(),
        WEIGHT_REF,
    );
    for (flags, message) in [
        (&["--lambda=typo"][..], "--lambda is not valid with --loss token-weighted"),
        (&["--label-smoothing", "typo"][..], "--label-smoothing is not supported with --loss apo-down or token-weighted"),
    ] {
        refuse(&[&resume_args[..], flags, &[MISSING]].concat(), message);
    }
    fs::write(&data, GOOD.replace("[1,0]", "[0,1]")).unwrap();
    refuse(&[&resume_args[..], &[m]].concat(), MISMATCH);
    fs::write(&data, GOOD.replace("[1,0]", "[1.00,-1e-42]")).unwrap();
    run(&[
        &resume_args[..],
        &["--beta", "3.0", "--beta=2.0", "--gamma=1.0", "--gamma", "0.50", m],
    ]
    .concat());
    let resumed = peek_trainer_state_metadata(&fork).unwrap();
    assert_eq!(resumed.preference_objective, Some(saved));
    assert_eq!(resumed.ema.unwrap().updates, 3);

    let (code, stdout, err) = run_code(&[
        "lora-train",
        "--resume",
        o,
        "--data",
        p,
        "--out",
        f,
        MISSING,
    ]);
    assert_eq!(
        (code, stdout.as_str(), err.as_str()),
        (
            Some(2),
            "",
            "lora-train: --resume does not support checkpoints with a preference_objective\n"
        )
    );

    let state_path = out.join(TRAINER_STATE_FILE);
    let sidecar = out.join(EMA_STATE_FILE);
    let invalid_ema = format!("--resume: invalid EMA state in {o}");
    let refuse_combined = |suffix| {
        for mode in ["--preflight-only", "--skip-preflight"] {
            refuse(&["dpo-train", "--resume", o, "--data", p, "--out", f, mode, "--cpu", MISSING], suffix);
        }
    };
    let mut stripped = state.clone();
    stripped.ema = None;
    assert!(sidecar.is_file());
    fs::write(&state_path, stripped.to_json()).unwrap();
    refuse_combined(&invalid_ema);

    let mut stripped = state.clone();
    stripped.preference_objective = None;
    fs::write(&state_path, stripped.to_json()).unwrap();
    refuse_combined(MISMATCH);
    let missing_sidecar = work.join("removed_ema_state.safetensors");
    fs::rename(&sidecar, &missing_sidecar).unwrap();
    refuse_combined(&invalid_ema);
    fs::rename(&missing_sidecar, &sidecar).unwrap();
    fs::write(&state_path, state.to_json()).unwrap();

    run(&[
        "dpo-train",
        APO,
        "--allow-base-ref",
        "--no-ref-cache",
        "--init-adapter",
        o,
        "--raw",
        "--cpu",
        "--skip-preflight",
        "--data",
        plain,
        "--steps=2",
        "--max-steps-this-run=1",
        "--out",
        f,
        m,
    ]);
    assert!(
        matches!(peek_trainer_state_metadata(&fork).unwrap().preference_objective,
        Some(PreferenceObjective::ApoDown { beta_bits, reference: PreferenceReferenceKind::BaseLive, .. })
        if beta_bits == 0.1f32.to_bits())
    );
    refuse(
        &[
            "dpo-train",
            "--resume",
            f,
            "--data",
            plain,
            "--out",
            o,
            "--cache-ref-logprobs",
            MISSING,
            MISSING,
        ],
        MISMATCH,
    );
    run(&[
        "dpo-train",
        "--resume",
        f,
        "--data",
        plain,
        "--out",
        f,
        "--cpu",
        "--skip-preflight",
        m,
    ]);

    run(&[
        "dpo-train",
        APO,
        "--ref-from-init-adapter",
        "--init-adapter",
        o,
        "--raw",
        "--cpu",
        "--skip-preflight",
        "--data",
        plain,
        "--steps=2",
        "--max-steps-this-run=1",
        "--out",
        a,
        m,
    ]);
    assert!(matches!(
        peek_trainer_state_metadata(&anchored)
            .unwrap()
            .preference_objective,
        Some(PreferenceObjective::ApoDown {
            reference: PreferenceReferenceKind::InitCache,
            ..
        })
    ));
    fs::remove_file(anchored.join("dpo_ref_meta.json")).unwrap();
    let state_path = anchored.join("trainer_state.json");
    let saved_state = peek_trainer_state_metadata(&anchored).unwrap();
    let mut stripped = saved_state.clone();
    stripped.preference_objective = None;
    fs::write(&state_path, stripped.to_json()).unwrap();
    for mode in ["--preflight-only", "--skip-preflight"] {
        refuse(
            &["dpo-train", "--resume", a, "--data", plain, "--out", a, mode, "--cpu", MISSING],
            MISMATCH,
        );
    }
    fs::write(&state_path, saved_state.to_json()).unwrap();
    let resumed = ["dpo-train", "--resume", a, "--data", plain, "--out", a];
    refuse_shadowed_number(&resumed, "--beta", "NaN", "0.1", BAD_BETA);
    for (flags, message) in [
        (&["--gamma=NaN"][..], "--gamma is not valid with --loss apo-down"),
        (&["--lambda", "typo"][..], "--lambda is not valid with --loss apo-down"),
        (&["--label-smoothing=typo"][..], "--label-smoothing is not supported with --loss apo-down or token-weighted"),
    ] {
        refuse(&[&resumed[..], flags, &[MISSING]].concat(), message);
    }
    for opt in ["no-ref-cache", "rewrite-ref-logprobs"] {
        let flag = format!("--{opt}");
        refuse(
            &[&resumed[..], &[&flag, MISSING]].concat(),
            &format!(
                "--{opt} cannot be combined with --resume on a checkpoint anchored to pi_ref = init_adapter"
            ),
        );
    }
    let missing_cache = |path: &str| {
        format!(
            "cannot recompute pi_ref = init_adapter reference logprobs during --resume (cache missing at {path}); pass --cache-ref-logprobs <file> pointing to the step-0 cache"
        )
    };
    refuse(
        &[&resumed[..], &["--cache-ref-logprobs", MISSING, MISSING]].concat(),
        &missing_cache(MISSING),
    );
    let cache = fs::read_dir(&anchored)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("ref_nlls_")
        })
        .unwrap();
    let copied_fork = work.join("anchored_fork");
    let af = copied_fork.to_str().unwrap();
    run(&[
        "dpo-train",
        "--resume",
        a,
        "--data",
        plain,
        "--out",
        af,
        "--cpu",
        "--skip-preflight",
        m,
    ]);
    fs::remove_file(&cache).unwrap();
    refuse(
        &[&resumed[..], &[m]].concat(),
        &missing_cache(cache.to_str().unwrap()),
    );
    second_microbatch_mismatch(
        &model,
        &out,
        &work.join("apo-mismatch.jsonl"),
        &work.join("refused"),
    );
}

fn second_microbatch_mismatch(model: &Path, init: &Path, data: &Path, out: &Path) {
    use rustymetal::dpo::chat::ChatDelimiters;
    use rustymetal::dpo::{
        RefCacheKey, RefPolicyMode, compute_ref_nlls_with_mode, save_ref_cache_atomic,
    };
    use rustymetal::lora::LoraAdapter;
    use rustymetal::nn::LlamaModel;
    use rustymetal::tokenizer::Tokenizer;
    use rustymetal::{Array, Device};

    fs::write(data, "{\"prompt\":\"a\",\"chosen\":\"b\",\"rejected\":\"c\"}\n{\"prompt\":\"d\",\"chosen\":\"ef\",\"rejected\":\"g\"}\n").unwrap();
    let tok = Tokenizer::from_file(model.join("tokenizer.json")).unwrap();
    let delim = ChatDelimiters::raw();
    let pairs = [
        delim.encode_pair(&tok, "a", "b", "c").unwrap(),
        delim.encode_pair(&tok, "d", "ef", "g").unwrap(),
    ];
    let key = RefCacheKey::from_model_path(&pairs, &delim, true, model, Some(init), 0)
        .unwrap()
        .with_ref_mode(RefPolicyMode::AttachedInitAdapter)
        .unwrap();
    let mut m = LlamaModel::load(model, Device::Cpu).unwrap();
    LoraAdapter::load_into(init, &mut m).unwrap();
    let (w, l) =
        compute_ref_nlls_with_mode(&mut m, &pairs, 0, RefPolicyMode::AttachedInitAdapter).unwrap();
    let mut w = w.to_vec().unwrap();
    w[1] = reference::ops::add(w[1], 0.125);
    let w = Array::from_slice(&w, &[2], Device::Cpu).unwrap();
    let cache = out.with_extension("safetensors");
    save_ref_cache_atomic(&cache, &w, &l, &key, Device::Cpu).unwrap();
    let (code, _, err) = run_code(&[
        "dpo-train",
        APO,
        "--beta=1",
        "--cpu",
        "--raw",
        "--skip-preflight",
        "--init-adapter",
        init.to_str().unwrap(),
        "--ref-from-init-adapter",
        "--cache-ref-logprobs",
        cache.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
        "--steps=1",
        "--accum=2",
        "--save-trainer-state",
        "--out",
        out.to_str().unwrap(),
        model.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.ends_with("dpo-train: APO-Down step-0 chosen reward differs from zero for pair 2 (tolerance 5e-3)\n"), "{err}");
    assert!(
        !out.exists(),
        "the first optimizer update must not publish output"
    );
}
