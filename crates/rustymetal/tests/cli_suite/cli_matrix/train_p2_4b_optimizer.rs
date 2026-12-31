use super::train_p2_4a_ema::{
    build_tiny_ckpt, build_tiny_optimizer_ckpt, write_tiny_hf_header_model,
};
use crate::{MISSING, TmpPath, run_code};
use rustymetal::lora::{
    CONFIG_FILE, EmaConfig, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE,
};
use rustymetal::{Array, Device};
use std::{fs, path::Path};

const FULL_RANK: &str = "riemannion requires full-rank LoRA factors";
const Q0: &str = "base_model.model.model.layers.0.self_attn.q_proj";
const Q1: &str = "base_model.model.model.layers.1.self_attn.q_proj";

fn refuses(cmd: &str, prefix: &str, model: &str, out: &str, args: &[&str], suffix: &str) {
    let mut all = vec![cmd, model, "--out", out, "--cpu"];
    all.extend_from_slice(args);
    let (code, stdout, stderr) = run_code(&all);
    assert_eq!(code, Some(2), "{all:?}: {stdout}\n{stderr}");
    assert_eq!(stderr, format!("{prefix}: {suffix}\n"), "{all:?}");
    assert!(!Path::new(out).exists(), "{all:?}");
}

fn config(dir: &Path, extra: &str) {
    fs::write(
        dir.join(CONFIG_FILE),
        format!(
            r#"{{"peft_type":"LORA","r":1,"lora_alpha":1,"target_modules":["q_proj"]{extra}}}"#
        ),
    )
    .unwrap();
}

fn factors(dir: &Path, prefix: &str, width: usize) {
    factor_pairs(dir, &[(prefix, width, width, 1)]);
}

fn factor_pairs(dir: &Path, pairs: &[(&str, usize, usize, usize)]) {
    let tensors: Vec<_> = pairs
        .iter()
        .flat_map(|&(prefix, input, output, rank)| {
            let mut a = vec![0.0; rank * input];
            let mut b = vec![0.0; output * rank];
            for i in 0..rank {
                a[i * input + i] = 1.0;
                b[i * rank + i] = 1.0;
            }
            [
                (
                    format!("{prefix}.lora_A.weight"),
                    Array::from_slice(&a, &[rank, input], Device::Cpu).unwrap(),
                ),
                (
                    format!("{prefix}.lora_B.weight"),
                    Array::from_slice(&b, &[output, rank], Device::Cpu).unwrap(),
                ),
            ]
        })
        .collect();
    let refs: Vec<_> = tensors
        .iter()
        .map(|(name, tensor)| (name.as_str(), tensor))
        .collect();
    rustymetal::safetensors::save(dir.join(WEIGHTS_FILE), &refs, &[]).unwrap();
}

pub(super) fn run_contract() {
    for msg in [
        "riemannion step refused: non-finite input or intermediate",
        "riemannion step refused: non-positive decay factor",
        "riemannion step refused: rank-deficient retraction",
    ] {
        let err = rustymetal::Error::Internal(msg.into());
        assert_eq!(
            rustymetal::lora::train_probe::optimizer_cli::exit_message(&err),
            Some(msg)
        );
    }
    let tmp = TmpPath::dir("train_riemannion", "cli");
    let out = tmp.join("out");
    let out = out.to_str().unwrap();
    let init = tmp.join("init");
    fs::create_dir_all(&init).unwrap();
    let model = tmp.join("model");
    write_tiny_hf_header_model(&model);
    let loops = tmp.join("loop");
    fs::create_dir_all(&loops).unwrap();
    fs::write(loops.join("config.json"), r#"{"model_type":"inkling2","num_hidden_layers":2,"loop_config":{"core_start":0,"core_end":2,"num_passes":2}}"#).unwrap();
    let resume = tmp.join("resume");
    build_tiny_ckpt(&resume, 6, None);
    for (cmd, prefix) in [
        ("lora-train", "lora-train"),
        ("lora_train", "lora-train"),
        ("lora", "lora-train"),
        ("dpo-train", "dpo-train"),
        ("dpo_train", "dpo-train"),
        ("dpo", "dpo-train"),
    ] {
        refuses(
            cmd,
            prefix,
            MISSING,
            out,
            &["--optimizer=Riemannion"],
            "--optimizer expects adamw or riemannion",
        );
        refuses(
            cmd,
            prefix,
            MISSING,
            out,
            &["--optimizer"],
            "--optimizer expects adamw or riemannion",
        );
        refuses(
            cmd,
            prefix,
            MISSING,
            out,
            &["--optimizer", "riemannion"],
            "--optimizer riemannion requires --init-adapter or --resume",
        );
        refuses(
            cmd,
            prefix,
            MISSING,
            out,
            &[
                "--optimizer=riemannion",
                "--resume",
                resume.to_str().unwrap(),
            ],
            "--optimizer riemannion does not match checkpoint optimizer_kind adamw",
        );
        let init_arg = [
            "--optimizer=riemannion",
            "--init-adapter",
            init.to_str().unwrap(),
        ];
        let suffix = |reason| {
            format!(
                "--optimizer riemannion supports dense 2D LoRA adapters only (refused: {reason})"
            )
        };
        for (extra, name, reason) in [
            (
                r#","use_dora":true"#,
                "model.layers.0.self_attn.q_proj",
                "DoRA",
            ),
            (
                "",
                "model.layers.0.mlp.experts.0.gate_proj",
                "packed expert tensors",
            ),
            (
                r#","modules_to_save":["lm_head"]"#,
                "model.layers.0.self_attn.q_proj",
                "modules_to_save",
            ),
        ] {
            config(&init, extra);
            factors(&init, name, 32);
            refuses(cmd, prefix, MISSING, out, &init_arg, &suffix(reason));
        }
        config(&init, r#","use_dora":true,"modules_to_save":["lm_head"]"#);
        let p = init.join(CONFIG_FILE);
        fs::write(
            &p,
            fs::read_to_string(&p)
                .unwrap()
                .replace("\"LORA\"", "\"IA3\""),
        )
        .unwrap();
        refuses(cmd, prefix, MISSING, out, &init_arg, &suffix("IA3"));
        config(&init, "");
        refuses(
            cmd,
            prefix,
            MISSING,
            out,
            &[
                &init_arg[..],
                &["--loraplus-lr-ratio=2", "--max-lora-frob=1"],
            ]
            .concat(),
            &suffix("--loraplus-lr-ratio must equal 1"),
        );
        refuses(
            cmd,
            prefix,
            MISSING,
            out,
            &[&init_arg[..], &["--max-lora-frob", "1"]].concat(),
            &suffix("--max-lora-frob"),
        );
        refuses(
            cmd,
            prefix,
            loops.to_str().unwrap(),
            out,
            &init_arg,
            &suffix("non-resident or looped base layers"),
        );
        for (name, width) in [
            ("model.layers.0.self_attn.q_proj", 32),
            ("base_model.model.model.layers.0.self_attn.unknown_proj", 32),
            ("base_model.model.model.layers.2.self_attn.q_proj", 32),
            (Q0, 31),
            // Both layers are selected, but only layer 0 has a pair.
            (Q0, 32),
        ] {
            factors(&init, name, width);
            refuses(
                cmd,
                prefix,
                model.to_str().unwrap(),
                out,
                &init_arg,
                FULL_RANK,
            );
        }
        config(
            &init,
            r#","layers_to_transform":[0],"rank_pattern":{"^model.layers.0.self_attn.q_proj":1},"alpha_pattern":{"^model.layers.0.self_attn.q_proj":2}"#,
        );
        let config_file = init.join(CONFIG_FILE);
        let contents = fs::read_to_string(&config_file)
            .unwrap()
            .replace("\"r\":1", "\"r\":2");
        fs::write(&config_file, contents).unwrap();
        factors(&init, Q0, 32);
        let mut args = vec![
            cmd,
            model.to_str().unwrap(),
            "--cpu",
            "--out",
            out,
            "--preflight-only",
            "--skip-preflight",
            "--raw",
        ];
        if prefix == "dpo-train" {
            args.push("--allow-base-ref");
        }
        args.extend(init_arg);
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(0), "{args:?}: {stdout}\n{stderr}");
        assert!(!Path::new(out).exists());
    }
    for (cmd, tail, message) in [
        (
            "lora-train",
            vec!["--init-adapter", MISSING],
            "--resume and --init-adapter are mutually exclusive",
        ),
        (
            "dpo-train",
            vec!["--init-adapter", MISSING],
            "--resume and --init-adapter are mutually exclusive",
        ),
        (
            "lora-train",
            vec!["--rank", "2"],
            "--resume loads an existing adapter and trainer state and cannot be combined with adapter-creation flags",
        ),
        (
            "dpo-train",
            vec!["--rank", "2"],
            "--resume loads an existing adapter and trainer state and cannot be combined with adapter-creation flags",
        ),
    ] {
        let mut args = vec![cmd, MISSING, "--out", out, "--cpu", "--resume", MISSING];
        args.extend(tail);
        let (code, _, stderr) = run_code(&args);
        assert_eq!(code, Some(1), "{args:?}: {stderr}");
        assert!(stderr.contains(message), "{args:?}: {stderr}");
        assert!(!Path::new(out).exists());
    }
    binding_refusals(&tmp, out);
    gguf_placements(&tmp, &init, out);
    vfdpo_optimizer_resume(&tmp);
}

fn vfdpo_optimizer_resume(tmp: &Path) {
    use rustymetal::lora::checkpoint::{PreferenceObjective, peek_trainer_state_metadata};

    let model = tmp.join("vfdpo-model");
    crate::write_tiny_model(&model);
    let config_path = model.join("config.json");
    let base = fs::read_to_string(&config_path).unwrap();
    fs::write(
        &config_path,
        format!("{{\"max_position_embeddings\":64,{}", &base[1..]),
    )
    .unwrap();
    let init = tmp.join("vfdpo-init");
    fs::create_dir(&init).unwrap();
    config(&init, "");
    factors(&init, Q0, 32);
    let data = tmp.join("vfdpo-pairs.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"a\",\"chosen\":\"bc\",\"rejected\":\"cd\"}\n",
    )
    .unwrap();
    let common = [
        "dpo-train",
        "--cpu",
        "--raw",
        "--low-mem",
        "--checkpoint-every=0",
        "--data",
        data.to_str().unwrap(),
        model.to_str().unwrap(),
    ];
    let run = |tail: &[&str], extra: &[&str]| {
        let args = [&common[..], tail, extra].concat();
        let (code, _, stderr) = run_code(&args);
        assert_eq!(code, Some(0), "{args:?}: {stderr}");
        stderr
    };
    for (ema, ema_flags) in [(false, &[][..]), (true, &["--ema-decay=0.5"][..])] {
        let first = tmp.join(format!("vfdpo-first-{ema}"));
        let second = tmp.join(format!("vfdpo-second-{ema}"));
        let warm_start = [
            "--loss=vfdpo",
            "--optimizer=riemannion",
            "--init-adapter",
            init.to_str().unwrap(),
            "--allow-base-ref",
            "--rollout-max-tokens=2",
            "--steps=2",
            "--out",
            first.to_str().unwrap(),
        ];
        let warm_start = [&warm_start[..], ema_flags].concat();
        check_vfdpo_preflight(&model, ema, || {
            let report = run(&warm_start, &["--preflight-only"]);
            assert!(
                !first.exists(),
                "warm-start preflight created its output (EMA={ema})"
            );
            report
        });
        run(&warm_start, &["--max-steps-this-run=1"]);
        let saved = peek_trainer_state_metadata(&first).unwrap();
        assert_eq!(saved.completed_steps, 1);
        assert_eq!(saved.ema.is_some(), ema);

        let resume = ["--resume", first.to_str().unwrap()];
        fs::create_dir(&second).unwrap();
        let marker = second.join("marker");
        let marker_bytes = b"preflight output marker\n";
        fs::write(&marker, marker_bytes).unwrap();
        let resume = [&resume[..], &["--out", second.to_str().unwrap()]].concat();
        check_vfdpo_preflight(&model, ema, || {
            // Omit the EMA flag so this must resolve EMA from the saved checkpoint.
            let report = run(&resume, &["--preflight-only"]);
            let entries = fs::read_dir(&second)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect::<Vec<_>>();
            assert_eq!(entries.as_slice(), std::slice::from_ref(&marker));
            assert_eq!(fs::read(&marker).unwrap(), marker_bytes);
            report
        });
        fs::remove_file(marker).unwrap();
        fs::remove_dir(&second).unwrap();
        run(&resume, &[]);
        let second = peek_trainer_state_metadata(&second).unwrap();
        assert_eq!(second.completed_steps, 2);
        assert_eq!(second.optimizer_kind, "riemannion");
        assert!(second.riemannion.is_some());
        assert_eq!(second.ema.is_some(), ema);
        assert!(matches!(
            second.preference_objective,
            Some(PreferenceObjective::Vfdpo { .. })
        ));
        assert_eq!(second.preference_objective, saved.preference_objective);
    }
}

fn check_vfdpo_preflight(model: &Path, ema: bool, preflight: impl Fn() -> String) {
    use rustymetal::lora::{EmaMemoryFootprint, RiemannionMemory};
    use rustymetal::preflight::{estimate_weight_bytes_with, multiplier_for};
    use std::io::Write;

    const GIB: u64 = 1 << 30;
    const POOL_BYTES: u64 = 256 << 20; // --low-mem
    let shapes: [&[usize]; 2] = [&[1, 32], &[32, 1]];
    let elements = 64;
    let memory = RiemannionMemory::from_shapes(shapes, false).unwrap();
    let master_bytes = 4 * elements;
    let tangent_bytes = 4 * elements;
    let shadow_bytes = if ema { 4 * elements } else { 0 };
    let trainable = master_bytes
        + tangent_bytes
        + 8 * elements
        + memory.staging_and_workspace_bytes
        + memory.allocation_padding_bytes(ema)
        + shadow_bytes;

    let report = preflight();
    let online_report = report
        .lines()
        .find_map(|line| line.strip_prefix("vfDPO preflight "))
        .unwrap_or_else(|| panic!("missing detached vfDPO report (EMA={ema}): {report}"));
    let (offline, online) = online_report.split_once(" offline bytes, ").unwrap();
    let online = online
        .strip_suffix(" online bytes (exact-cacheless-prefix-v1)")
        .unwrap();
    let ema_scratch = if ema {
        EmaMemoryFootprint::from_param_specs(&[(32, false), (32, false)], false).peak_scratch_bytes
    } else {
        0
    };
    let activation = offline
        .parse::<u64>()
        .unwrap()
        .max(online.parse().unwrap())
        .max(ema_scratch);
    let multiplier = multiplier_for(true, metal::sys::vm_page_size());
    let weight_bytes = estimate_weight_bytes_with(model, true).unwrap() * multiplier;
    let unpadded_peak = weight_bytes + trainable + activation + POOL_BYTES;
    let trainable_field = format!(" + trainable/AdamW {:.1} + ", trainable as f64 / GIB as f64);

    // Bracket the 0.35 GiB rounding boundary using a sparse weight shard. A missing
    // term or a duplicate EMA shadow charge moves one of the two printed peaks.
    let first_rounded_up = (7 * GIB).div_ceil(20);
    let padding_below = (first_rounded_up - 1 - unpadded_peak) / multiplier;
    let shard = model.join("preflight-padding.safetensors");
    for (padding, rounded_peak) in [(padding_below, "0.3"), (padding_below + 1, "0.4")] {
        let header = format!(
            r#"{{"padding":{{"dtype":"U8","shape":[{padding}],"data_offsets":[0,{padding}]}}}}"#
        );
        let mut file = fs::File::create(&shard).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.set_len(8 + header.len() as u64 + padding).unwrap();
        drop(file);

        let report = preflight();
        let peak = report
            .lines()
            .find(|line| line.starts_with("preflight: estimated peak "))
            .unwrap();
        assert!(
            peak.contains(&trainable_field),
            "expected {trainable} trainable bytes (EMA={ema}): {report}"
        );
        assert!(
            peak.starts_with(&format!("preflight: estimated peak {rounded_peak} GiB = ")),
            "expected {trainable} trainable bytes at {padding} sparse weight bytes (EMA={ema}): {report}"
        );
    }
    fs::remove_file(shard).unwrap();
}

fn binding_refusals(tmp: &Path, out: &str) {
    use rustymetal::json::{self, Json};
    for ema in [None, Some(EmaConfig::new(0.5, 1).unwrap())] {
        let load = |riemannion| {
            let dir = tmp.join(format!("binding-{riemannion}-{}", ema.is_some()));
            build_tiny_optimizer_ckpt(&dir, 6, ema, riemannion);
            let path = dir.join(TRAINER_STATE_FILE);
            let json = json::parse(&fs::read_to_string(&path).unwrap()).unwrap();
            (dir, path, json)
        };
        let adamw = load(false);
        let riemannion = load(true);
        for ((dir, path, original), (_, _, replacement)) in
            [(&adamw, &riemannion), (&riemannion, &adamw)]
        {
            let sidecar = dir.join(OPTIMIZER_STATE_FILE);
            for sidecar_case in ["present", "missing", "directory"] {
                match sidecar_case {
                    "missing" => fs::remove_file(&sidecar).unwrap(),
                    "directory" => fs::create_dir(&sidecar).unwrap(),
                    _ => {}
                }
                for swap_payload in [false, true] {
                    let mut fields = original.as_object().unwrap().to_vec();
                    let tag = replacement.get("optimizer_kind").unwrap();
                    fields.retain(|(key, _)| {
                        key != "optimizer_kind"
                            && (!swap_payload || !matches!(key.as_str(), "adamw" | "riemannion"))
                    });
                    fields.push(("optimizer_kind".into(), tag.clone()));
                    if swap_payload {
                        fields.push(("adamw".into(), replacement.get("adamw").unwrap().clone()));
                        if let Some(block) = replacement.get("riemannion") {
                            fields.push(("riemannion".into(), block.clone()));
                        }
                    }
                    fs::write(path, Json::Object(fields).to_json()).unwrap();
                    for cmd in ["lora-train", "dpo-train"] {
                        let (code, _, stderr) = run_code(&[
                            cmd,
                            MISSING,
                            "--out",
                            out,
                            "--cpu",
                            "--resume",
                            dir.to_str().unwrap(),
                        ]);
                        assert_eq!(code, Some(2), "{swap_payload} {cmd}: {stderr}");
                        assert!(
                            stderr.starts_with(&format!(
                                "{cmd}: trainer_state.json: checkpoint_id mismatch ("
                            )),
                            "{stderr}"
                        );
                        assert_eq!(stderr.lines().count(), 1);
                        assert!(!Path::new(out).exists());
                    }
                }
            }
        }
    }
}

fn gguf_placements(tmp: &Path, init: &Path, out: &str) {
    use crate::gguf_writer::{Md, T, build, build_sparse, strs};
    use rustymetal::gguf::GgmlType;
    let tokens: Vec<_> = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?-:'ĊĠ"
        .chars()
        .map(|c| c.to_string())
        .collect();
    let labels: Vec<_> = tokens.iter().map(String::as_str).collect();
    let vocab = tokens.len();
    let metadata = [
        ("general.architecture", Md::Str("qwen3".into())),
        ("qwen3.block_count", Md::U32(2)),
        ("qwen3.context_length", Md::U32(1024)),
        ("qwen3.embedding_length", Md::U32(32)),
        ("qwen3.feed_forward_length", Md::U32(64)),
        ("qwen3.attention.head_count", Md::U32(2)),
        ("qwen3.attention.head_count_kv", Md::U32(2)),
        ("qwen3.attention.key_length", Md::U32(16)),
        ("qwen3.attention.layer_norm_rms_epsilon", Md::F32(1e-6)),
        ("qwen3.vocab_size", Md::U32(vocab as u32)),
        ("tokenizer.ggml.model", Md::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Md::Str("qwen2".into())),
        ("tokenizer.ggml.tokens", strs(&labels)),
        ("tokenizer.ggml.merges", strs(&[])),
    ];
    let weights = |name: &str| T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: vec![32, vocab as u64],
        data: vec![0; 32 * vocab * 4],
    };
    let write_model = |path: &Path, sparse_rows: u64| {
        let mut ts = vec![weights("token_embd.weight"), weights("output.weight")];
        if sparse_rows > 0 {
            ts.push(T {
                name: "blk.0.ffn_up.weight".into(),
                ty: GgmlType::F32,
                dims: vec![32, sparse_rows],
                data: Vec::new(),
            });
        }
        let (mut file, spans) = build_sparse(&metadata, &ts, 32, 0);
        let start = file.len();
        for (offset, data) in spans {
            file.resize(start + offset, 0);
            file.extend(data);
        }
        fs::write(path, &file).unwrap();
        if sparse_rows > 0 {
            fs::OpenOptions::new()
                .write(true)
                .open(path)
                .unwrap()
                .set_len(file.len() as u64 + sparse_rows * 32 * 4)
                .unwrap();
        }
    };
    let tiny = tmp.join("resident.gguf");
    write_model(&tiny, 0);
    let init_flags = [
        "--optimizer=riemannion",
        "--init-adapter",
        init.to_str().unwrap(),
    ];
    let tail = [
        &[
            "--out",
            out,
            "--preflight-only",
            "--skip-preflight",
            "--raw",
        ][..],
        &init_flags,
    ]
    .concat();
    for (cmd, flags) in [
        ("lora-train", &["--cpu", "--offload", "none"][..]),
        ("dpo-train", &["--cpu", "--allow-base-ref"][..]),
    ] {
        let args = [&[cmd, tiny.to_str().unwrap()][..], flags, &tail].concat();
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(0), "{args:?}: {stdout}\n{stderr}");
        assert!(!Path::new(out).exists());
    }
    #[cfg(target_os = "macos")]
    {
        let cap = rustymetal::preflight::offload_memory(&rustymetal::preflight::probe())
            .usable_budget_bytes
            .unwrap();
        let path = tmp.join("auto-host-embed.gguf");
        write_model(&path, cap.div_ceil(128) + 1);
        for cmd in ["lora-train", "dpo-train"] {
            let args = [&[cmd, path.to_str().unwrap()][..], &tail].concat();
            let (code, _, stderr) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {stderr}");
            assert_eq!(
                stderr,
                format!(
                    "{cmd}: --optimizer riemannion supports dense 2D LoRA adapters only (refused: non-resident or looped base layers)\n"
                )
            );
            assert!(!Path::new(out).exists());
        }
    }

    config(init, "");
    for cmd in ["lora-train", "dpo-train"] {
        refuses(
            cmd,
            cmd,
            tiny.to_str().unwrap(),
            out,
            &init_flags,
            FULL_RANK,
        );
    }

    let mixed = tmp.join("mixed-minicpm5.gguf");
    let keys: Vec<_> = metadata
        .iter()
        .map(|(key, _)| key.replace("qwen3.", "minicpm5_moe."))
        .collect();
    let mut mixed_metadata: Vec<_> = keys
        .iter()
        .zip(&metadata)
        .map(|(key, (_, val))| (key.as_str(), val.clone()))
        .collect();
    mixed_metadata[0].1 = Md::Str("minicpm5_moe".into());
    mixed_metadata.push((
        "minicpm5_moe.attention.attn_gate_folded",
        Md::Arr(7, vec![Md::Bool(true), Md::Bool(false)]),
    ));
    let query = |name: &str| T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: vec![32, 32],
        data: vec![0; 32 * 32 * 4],
    };
    fs::write(
        &mixed,
        build(
            &mixed_metadata,
            &[
                weights("token_embd.weight"),
                weights("output.weight"),
                query("blk.0.attn_q.weight"),
                query("blk.1.attn_q.weight"),
                query("blk.1.attn_gate.weight"),
            ],
            32,
        ),
    )
    .unwrap();
    config(
        init,
        r#","rank_pattern":{"^model.layers.1.self_attn.q_proj":2},"alpha_pattern":{"^model.layers.1.self_attn.q_proj":4}"#,
    );
    for (cmd, flags) in [
        ("lora-train", &["--cpu", "--offload", "none"][..]),
        ("dpo-train", &["--cpu", "--allow-base-ref"][..]),
    ] {
        let model = mixed.to_str().unwrap();
        let args = [&[cmd, model][..], flags, &tail].concat();
        factor_pairs(init, &[(Q0, 32, 32, 1), (Q1, 32, 64, 2)]);
        let (code, stdout, stderr) = run_code(&args);
        assert_eq!(code, Some(0), "{args:?}: {stdout}\n{stderr}");
        assert!(!Path::new(out).exists());
        for (folded_width, gated_width, gated_rank) in [(64, 64, 2), (32, 32, 2), (32, 64, 1)] {
            factor_pairs(
                init,
                &[(Q0, 32, folded_width, 1), (Q1, 32, gated_width, gated_rank)],
            );
            refuses(cmd, cmd, model, out, &init_flags, FULL_RANK);
        }
    }
}
