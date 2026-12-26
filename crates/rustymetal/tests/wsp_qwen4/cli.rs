//! Qwen4 WSP and LoRA CLI regressions using synthetic GGUF fixtures.

use super::*;

#[test]
fn qwen4_regime2_uses_explicit_expert_output_delta() -> Result<()> {
    use rustymetal::wsp::{ALGO_MOE_F64, CovStreamingWriter};
    let work = TmpPath::dir("qwen4-regime2", "work");
    let base = work.join("base.gguf");
    let cov = work.join("retain.cov");
    let axioms = work.join("axioms.jsonl");
    tiny_qwen4::write_dense_f32(&base)?;
    let original = load(&base, Device::Cpu, &Default::default())?;
    let tokens = [1, 8, 5, 13, 21, 9];
    let layer = 3;
    let tap = rustymetal::qwen4::probe_mlp_activations(&original, &tokens, &[layer], Some(&[4]), 1)?;
    let MlpActivationKind::Moe { idx, weights, expert_act, .. } = &tap[0].kind else { panic!("expected routed MoE") };
    let expert = idx.to_bits()?[0] as usize;
    let gates = weights.to_vec()?;
    let ratio = f64::from(gates[0]) / gates.iter().map(|&g| f64::from(g)).sum::<f64>();
    let d_ff = expert_act.shape()[2];
    let key = &expert_act.to_vec()?[..d_ff];
    let delta: Vec<_> = tiny_qwen4::det_vec(307, original.config.hidden_size, 0.002)
        .into_iter().map(f64::from).collect();
    let delta_hex: Vec<_> = delta.iter().map(|v| format!("\"{:016x}\"", v.to_bits())).collect();
    let before = down(&original, layer).try_slice(0, expert, expert + 1)?.to_vec()?;
    let mut writer = CovStreamingWriter::new(&cov, &[&base])?;
    let gram = reference::cholesky::PackedTileCholesky::new_zeroed(d_ff);
    writer.push_entry(layer, "moe_down", Some(expert), ALGO_MOE_F64, &gram)?;
    writer.finish(&cov, &original.w0_identity().unwrap().w0_sha256, &"0".repeat(64), 1, &[&base])?;

    for (subcommand, axiom_flag, gate_share) in [("edit", "--kv-axioms", 1.0), ("implant", "--axioms", ratio)] {
        let out = work.join(subcommand);
        let state = work.join(format!("{subcommand}.json"));
        let run = || {
            std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
                .args(["wsp", subcommand, "--cpu", "--targets", "routed-experts", "--max-kl", "1",
                    "--ridge-lambda", "1e-10", "--null-lambda", "0", "--dense-nullspace", "--model"])
                .arg(&base).arg(axiom_flag).arg(&axioms).arg("--load-cov").arg(&cov)
                .arg("--out").arg(&out).arg("--session-state").arg(&state).output()
                .unwrap_or_else(|e| panic!("run WSP {subcommand}: {e}"))
        };
        let prefix = format!(r#"{{"prompt_tokens":{tokens:?},"key_pos":4,"target_prompt_tokens":{tokens:?},"target_pos":4,"layer":{layer},"expert":{expert}"#);
        std::fs::write(&axioms, format!("{prefix}}}")).unwrap();
        let refusal = run();
        assert_eq!(refusal.status.code(), Some(2), "{}", String::from_utf8_lossy(&refusal.stderr));
        assert!(String::from_utf8_lossy(&refusal.stderr).contains(
            "wsp-nullspace: Qwen4 axioms require explicit v_delta_f64_bits_hex in pre-hc_combine expert-output space",
        ));
        std::fs::write(&axioms, format!(r#"{prefix},"v_delta_f64_bits_hex":[{}]}}"#, delta_hex.join(","))).unwrap();
        assert_success(run());
        let mut edited = load(&base, Device::Cpu, &Default::default())?;
        assert_eq!(rustymetal::wsp::apply_wsp_routed_experts_only_patch(&mut edited, &base, &state)?.ops_applied, 1);
        let after = down(&edited, layer).try_slice(0, expert, expert + 1)?.to_vec()?;
        for (row, &d) in delta.iter().enumerate() {
            let start = row * d_ff;
            let actual: f64 = key.iter().enumerate().map(|(j, &k)| {
                (f64::from(after[start + j]) - f64::from(before[start + j])) * f64::from(k)
            }).sum();
            let expect = d * gate_share;
            assert!((actual - expect).abs() < 3e-7, "{subcommand}: row {row}: got {actual}, want {expect}");
        }
    }
    Ok(())
}

#[test]
fn qwen4_cli_refuses_invalid_training_and_offload_flags_before_weights() -> Result<()> {
    use std::ffi::OsStr;
    let run = |words: &[&str]| cli(&words.iter().map(OsStr::new).collect::<Vec<_>>());
    let model = "/nonexistent/model";
    let output = "/nonexistent/out";
    let cases: &[(&[&str], &str)] = &[
        (&["wsp", "apply-edits", "--model", model, "--edits", "/nonexistent/edit.safetensors",
            "--out", output, "--ple", "/nonexistent/ple.gguf", "--offload", "engram"],
            "wsp: --ple and --offload require a GGUF model"),
        (&["dpo-train", "--targets", "routed-experts", "--train-norms", "--out", output, model],
            "dpo-train: --targets routed-experts is not supported"),
        (&["lora-train", "--grad-checkpoint", "2", "--out", output, model], "usage: lora_train"),
        (&["lora-train", "--grad-checkpoint=1", "--out", output, model],
            "lora-train: --grad-checkpoint is a boolean flag; use --checkpoint-every N to set the interval"),
        (&["lora-train", "--targets", "routed-experts", "--experts", "abc", "--out", output, model],
            "lora-train: --experts invalid expert index \"abc\""),
        (&["lora-train", "--targets", "routed-experts", "--expert-mask", "/nonexistent/mask.json", "--out", output, model],
            "lora-train: --expert-mask \"/nonexistent/mask.json\""),
        (&["lora-train", "--cpu", "--offload=engram", "--out", output, model],
            "--cpu cannot be combined with --offload engram"),
        (&["lora-merge", "--cpu", "--offload", "engram", "--adapter", "/nonexistent/adapter", model],
            "--cpu cannot be combined with --offload engram"),
        (&["wsp", "build-cov", "--cpu", "--ple=/nonexistent/ple.gguf", "--offload=engram"],
            "--cpu cannot be combined with --offload engram"),
        (&["lora-train", "--offload=moe", "--out", output, model], "--offload: expected auto, engram or none"),
        (&["lora-merge", "--ple=", "--adapter", "/nonexistent/adapter", model], "--ple: expected a path"),
    ];
    for (args, message) in cases {
        let out = run(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        assert!(String::from_utf8_lossy(&out.stderr).contains(message), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
    let accepted_flags = run(&["wsp", "build-cov", "--ple=/nonexistent/ple.gguf", "--offload=engram"]);
    assert_eq!(accepted_flags.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&accepted_flags.stderr).contains("build-cov requires --model"));
    assert_success(run(&["wsp", "build-cov", "--ple", "--help"]));

    let base = TmpPath::new("qwen4-merge-header-source", "model.gguf");
    let header = TmpPath::new("qwen4-merge-header", "model.gguf");
    tiny_qwen4::write_dense(&base, 4)?;
    let g = Gguf::open_header_only(&base, Device::Cpu)?;
    let specs: Vec<_> = g.tensors().iter().filter(|t| t.name != "token_embd.weight").map(|t| {
        rustymetal::gguf_write::TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }
    }).collect();
    let (metadata_only, layout) = rustymetal::gguf_write::header_bytes(&g.header().metadata, &specs)?;
    let mut file = std::fs::File::create(&header).unwrap();
    std::io::Write::write_all(&mut file, &metadata_only).unwrap();
    let (offset, bytes) = layout.last().copied().unwrap();
    file.set_len((metadata_only.len() + offset + bytes) as u64).unwrap();
    let out = cli(&["lora-merge", "--cpu", "--base"].into_iter().map(OsStr::new)
        .chain([header.as_os_str(), OsStr::new("--adapter"), OsStr::new("/nonexistent/adapter"),
            OsStr::new("--dtype"), OsStr::new("f16")]).collect::<Vec<_>>());
    assert_eq!(out.status.code(), Some(2), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stderr).contains(
        "LoRA merge_into with target_dtype conversion is not supported on Qwen4 models (pass target_dtype = None)",
    ));
    Ok(())
}

#[test]
fn qwen4_wsp_cli_build_cov_unlearn_implant_and_ple_state() {
    use std::ffi::OsStr;
    let work = TmpPath::dir("qwen4-wsp-cli", "work");
    let model = work.join("base.gguf");
    tiny_qwen4::write_dense(&model, 4).unwrap();
    let spans = work.join("spans.jsonl");
    let axioms = work.join("axioms.jsonl");
    let cov = work.join("base.cov");
    let corpus = work.join("retain.txt");
    let state = work.join("session.json");
    let unlearn_out = work.join("unlearn");
    let implant_out = work.join("implant");
    std::fs::write(&spans, r#"{"prompt_tokens":[1,2,5,4,8,7,9],"neg_span":[2,4],"pos_span":[4,7]}"#).unwrap();
    let delta: Vec<_> = (0..64).map(|i| format!("\"{:016x}\"", (i as f64 * 1e-6).to_bits())).collect();
    std::fs::write(&axioms, format!(
        r#"{{"prompt_tokens":[1,2,5,4,8,7,9],"key_pos":4,"target_prompt_tokens":[1,2,5,4,8,7,9],"target_pos":4,"layer":3,"v_delta_f64_bits_hex":[{}]}}"#,
        delta.join(","),
    )).unwrap();
    std::fs::write(&corpus, "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvw").unwrap();

    let mk = |flags: &[(&str, &Path)], words: &[&str]| {
        let mut args: Vec<&OsStr> = words.iter().map(OsStr::new).collect();
        args.extend([OsStr::new("--model"), model.as_os_str(), OsStr::new("--ple"), model.as_os_str(),
            OsStr::new("--offload"), OsStr::new("engram")]);
        for &(flag, path) in flags {
            args.extend([OsStr::new(flag), path.as_os_str()]);
        }
        cli(&args)
    };
    assert_success(mk(
        &[("--corpus", &corpus), ("--save-cov", &cov)],
        &["wsp", "build-cov", "--target", "moe", "--layers", "3", "--layer-chunk", "1"],
    ));
    assert_success(mk(
        &[("--forget-spans", &spans), ("--retain-spans", &spans), ("--retain-corpus", &corpus),
            ("--load-cov", &cov), ("--session-state", &state), ("--out", &unlearn_out)],
        &["wsp", "unlearn", "--targets", "routed-experts", "--layer-range", "3..4",
            "--top-cols", "4", "--ple-damp", "0.5", "--max-kl", "1.0"],
    ));
    assert_success(mk(
        &[("--axioms", &axioms), ("--load-cov", &cov), ("--session-state", &state), ("--out", &implant_out)],
        &["wsp", "implant", "--targets", "routed-experts", "--top-cols", "4", "--max-kl", "1.0"],
    ));
    for (dir, expected) in [(&unlearn_out, "ple_rows_damped"), (&implant_out, "accepted")] {
        let json = rustymetal::json::parse_bytes(&std::fs::read(dir.join("edits.json")).unwrap()).unwrap();
        assert!(json.get(expected).is_some());
    }
    assert!(state.is_file());
}

#[test]
fn qwen4_lora_cli_routed_expert_flags_preflight_and_refusals() {
    use std::ffi::OsStr;
    let work = TmpPath::dir("qwen4-lora-cli", "work");
    let model = work.join("base.gguf");
    tiny_qwen4::write_dense(&model, 4).unwrap();
    let data = work.join("train.jsonl");
    std::fs::write(&data, r#"{"prompt":"abc","response":"def"}"#).unwrap();
    let mask = work.join("mask.json");
    std::fs::write(&mask, "[1,0,1,0]").unwrap();
    let out = work.join("lora");

    let run = |words: &[&str], files: &[(&str, &Path)]| {
        let mut args: Vec<&OsStr> = words.iter().map(OsStr::new).collect();
        args.push(model.as_os_str());
        for &(flag, path) in files {
            args.extend([OsStr::new(flag), path.as_os_str()]);
        }
        cli(&args)
    };
    assert_success(run(
        &["lora-train", "--targets", "routed-experts", "--experts", "0,2", "--grad-checkpoint", "--checkpoint-every", "1",
            "--preflight-only", "--raw", "--no-append-eos", "--offload", "none"],
        &[("--data", &data), ("--ple", &model)],
    ));
    assert_success(run(
        &["lora-train", "--targets", "routed-experts", "--grad-checkpoint", "--raw", "--no-append-eos",
            "--steps", "2", "--max-steps-this-run", "1", "--rank", "2", "--offload", "engram"],
        &[("--data", &data), ("--expert-mask", &mask), ("--ple", &model), ("--out", &out)],
    ));
    assert_success(run(
        &["lora-merge", "--offload", "engram"], &[("--adapter", &out), ("--ple", &model)],
    ));
    let optimizer = out.join(rustymetal::lora::OPTIMIZER_STATE_FILE);
    std::fs::rename(&optimizer, work.join("unused_optimizer_state.safetensors")).unwrap();
    for flag in ["--init-adapter", "--resume"] {
        assert_success(run(
            &["lora-train", "--preflight-only", "--grad-checkpoint", "--raw", "--no-append-eos",
                "--offload", "engram"],
            &[(flag, &out), ("--data", &data), ("--ple", &model)],
        ));
    }
    assert!(!optimizer.exists());
    let refused_resume = run(
        &["lora-train", "--grad-checkpoint", "--raw", "--no-append-eos", "--offload", "engram"],
        &[("--resume", &out), ("--data", &data), ("--ple", &model), ("--out", &out)],
    );
    let stderr = String::from_utf8_lossy(&refused_resume.stderr);
    assert!(!refused_resume.status.success(), "{stderr}");
    assert!(stderr.contains(&format!(
        "--resume: missing optimizer_state.safetensors in {} (use --init-adapter {} for fresh AdamW)",
        out.display(), out.display(),
    )), "{stderr}");

    let refused_merge = run(
        &["lora-merge", "--dtype", "bf16"], &[("--adapter", &out)],
    );
    assert_eq!(refused_merge.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&refused_merge.stderr)
        .contains("LoRA merge_into with target_dtype conversion is not supported on Qwen4 models (pass target_dtype = None)"));

    for (flags, msg) in [
        (&["--targets", "routed-experts+attn"][..], "lora-train: --targets routed-experts cannot combine with other targets or trunk modules (routed-experts+attn)"),
        (&["--targets", "routed-experts", "--train-norms"], "lora-train: --targets routed-experts forbids --train-norms, --train-lm-head, and --modules-to-save"),
        (&["--targets", "routed-experts", "--checkpoint-every", "0"], "lora-train: Qwen4 requires a positive checkpoint interval"),
    ] {
        let mut args = vec!["lora-train", "--raw", "--no-append-eos", "--preflight-only"];
        args.extend(flags);
        let result = run(&args, &[("--data", &data)]);
        assert_eq!(result.status.code(), Some(2), "{}", String::from_utf8_lossy(&result.stderr));
        assert!(String::from_utf8_lossy(&result.stderr).contains(msg));
    }
    let over = run(&[
        "lora-train", "--preflight-only", "--raw", "--no-append-eos",
        "--targets", "routed-experts", "--grad-checkpoint", "--rank", "100000000",
    ], &[("--data", &data)]);
    assert_eq!(over.status.code(), Some(2), "{}", String::from_utf8_lossy(&over.stderr));
    assert!(String::from_utf8_lossy(&over.stderr).contains("exceeds 84.00 GiB"));
    let result = run(&["lora-train", "--preflight-only"], &[("--save-merged", &out)]);
    assert_eq!(result.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&result.stderr).contains("--save-merged requires a dense safetensors model directory (not a .gguf file)"));
}

#[test]
fn qwen4_large_ple_header_refuses_resident_before_reading_payload() -> Result<()> {
    use rustymetal::{gguf::GgmlType, gguf_write::{TensorSpec, header_bytes}};
    use std::io::Write;
    let base = TmpPath::new("qwen4-ple-limit", "model.gguf");
    tiny_qwen4::write_dense(&base, 4)?;
    let ple = TmpPath::new("qwen4-ple-limit", "ple.gguf");
    let (header, layout) = header_bytes(&[], &[TensorSpec {
        name: "per_layer_token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![32, (1 << 27) + 1],
    }])?;
    let mut f = std::fs::File::create(&ple).unwrap();
    f.write_all(&header).unwrap();
    let bytes = layout[0].1;
    f.set_len((header.len() + bytes) as u64).unwrap();
    drop(f);
    let opts = OffloadOptions { mode: OffloadMode::None, ple_shard: Some(ple.to_path_buf()), ..Default::default() };
    let err = load(&base, Device::Cpu, &opts);
    assert!(matches!(err, Err(rustymetal::Error::Unsupported(s)) if
        s == format!("wsp: Qwen4 PLE ({bytes} B) requires StreamedPleStore (--offload engram)")));
    let output = base.with_extension("cov");
    let flags: Vec<&std::ffi::OsStr> = ["wsp", "build-cov", "--cpu", "--offload", "none", "--model"]
        .iter().map(std::ffi::OsStr::new)
        .chain([base.as_os_str(), std::ffi::OsStr::new("--ple"), ple.as_os_str(),
            std::ffi::OsStr::new("--corpus"), base.as_os_str(),
            std::ffi::OsStr::new("--save-cov"), output.as_os_str()])
        .collect();
    let refused = cli(&flags);
    assert_eq!(refused.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&refused.stderr).contains(
        &format!("wsp: Qwen4 PLE ({bytes} B) requires StreamedPleStore (--offload engram)"),
    ));
    assert!(!output.exists());
    Ok(())
}

#[test]
fn qwen4_routed_lora_resume_and_merge_match_contiguous_across_epoch() -> Result<()> {
    use rustymetal::lora::checkpoint::peek_trainer_state;
    use rustymetal::lora::{CONFIG_FILE, OPTIMIZER_STATE_FILE, WEIGHTS_FILE};

    let work = TmpPath::dir("qwen4-routed-resume", "work");
    let base = work.join("base.gguf");
    tiny_qwen4::write_dense(&base, 4)?;
    let data = work.join("train.jsonl");
    std::fs::write(
        &data,
        "{\"prompt\":\"abc\",\"response\":\"def\"}\n{\"prompt\":\"ghi\",\"response\":\"jkl\"}\n",
    )
    .unwrap();
    let split = work.join("split");
    let continuous = work.join("continuous");
    let run = |out: &Path, extra: &[&std::ffi::OsStr]| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"));
        cmd.args([
            "lora-train",
            "--cpu",
            "--grad-checkpoint",
            "--raw",
            "--no-append-eos",
        ])
        .args(extra)
        .arg("--data")
        .arg(&data)
        .arg("--out")
        .arg(out)
        .arg(&base);
        cmd.output().unwrap()
    };
    let mut initial: Vec<_> = [
        "--targets",
        "routed-experts",
        "--experts",
        "0,2",
        "--rank",
        "2",
        "--steps",
        "3",
        "--dropout",
        "0.125",
        "--seed",
        "42",
        "--save-trainer-state",
    ]
    .map(std::ffi::OsStr::new)
    .into();
    assert_success(run(&continuous, &initial));
    initial.extend(["--max-steps-this-run", "2"].map(std::ffi::OsStr::new));
    assert_success(run(&split, &initial));
    let state = peek_trainer_state(&split, false)?;
    assert_eq!(
        (state.completed_steps, state.next_example_idx, state.epoch),
        (2, 2, 1)
    );
    assert_success(run(
        &split,
        &[std::ffi::OsStr::new("--resume"), split.as_os_str()],
    ));
    let state = peek_trainer_state(&split, true)?;
    assert_eq!(
        (state.completed_steps, state.next_example_idx, state.epoch),
        (3, 3, 1)
    );
    for name in [CONFIG_FILE, WEIGHTS_FILE, OPTIMIZER_STATE_FILE] {
        assert!(
            std::fs::read(split.join(name)).unwrap()
                == std::fs::read(continuous.join(name)).unwrap(),
            "split training differs from contiguous training in {name}"
        );
    }

    let mut resumed = load(&base, Device::Cpu, &Default::default())?;
    let mut uninterrupted = load(&base, Device::Cpu, &Default::default())?;
    let original_down = down(&resumed, 3).to_bits()?;
    LoraAdapter::load_into(&split, &mut resumed)?;
    LoraAdapter::load_into(&continuous, &mut uninterrupted)?;
    assert_eq!(
        resumed
            .adapter
            .as_ref()
            .unwrap()
            .config
            .routed_experts
            .as_deref(),
        Some(&[0, 2][..])
    );
    LoraAdapter::merge_attached(&mut resumed, None)?;
    LoraAdapter::merge_attached(&mut uninterrupted, None)?;
    assert!(resumed.adapter.is_none());
    let base_bits = |model: &LlamaModel| {
        rustymetal::lora::base_arrays(model)
            .iter()
            .map(|a| a.to_bits())
            .collect::<Result<Vec<_>>>()
    };
    assert_eq!(base_bits(&resumed)?, base_bits(&uninterrupted)?);
    let merged_down = down(&resumed, 3).to_bits()?;
    let stride = original_down.len() / 4;
    for e in [1, 3] {
        assert_eq!(
            merged_down[e * stride..(e + 1) * stride],
            original_down[e * stride..(e + 1) * stride]
        );
    }
    assert_ne!(
        merged_down, original_down,
        "training must change a selected expert"
    );
    Ok(())
}
