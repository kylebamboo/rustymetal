use super::train_p2_4a_ema::{build_tiny_ckpt, write_tiny_hf_header_model};
use crate::{MISSING, TmpPath, run_code};
use rustymetal::lora::{CONFIG_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use rustymetal::{Array, Device};
use std::{fs, path::Path};

fn refuses(cmd: &str, prefix: &str, model: &str, out: &str, args: &[&str], suffix: &str) {
    let mut all = vec![cmd, model, "--out", out, "--cpu"];
    all.extend_from_slice(args);
    let (code, stdout, stderr) = run_code(&all);
    assert_eq!(code, Some(2), "{all:?}: {stdout}\n{stderr}");
    assert_eq!(stderr, format!("{prefix}: {suffix}\n"), "{all:?}");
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

fn factors(dir: &Path, prefix: &str) {
    let a = Array::from_slice(&[1.0], &[1, 1], Device::Cpu).unwrap();
    let b = Array::from_slice(&[1.0], &[1, 1], Device::Cpu).unwrap();
    rustymetal::safetensors::save(
        dir.join(WEIGHTS_FILE),
        &[
            (format!("{prefix}.lora_A.weight").as_str(), &a),
            (format!("{prefix}.lora_B.weight").as_str(), &b),
        ],
        &[],
    )
    .unwrap();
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
        ("dpo-train", "dpo-train"),
        ("dpo_train", "dpo-train"),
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
            factors(&init, name);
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
        let mut args = vec![
            cmd,
            model.to_str().unwrap(),
            "--cpu",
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
    }
    let manifest = resume.join(TRAINER_STATE_FILE);
    let flipped = fs::read_to_string(&manifest).unwrap().replace(
        "\"optimizer_kind\": \"adamw\"",
        "\"optimizer_kind\": \"riemannion\"",
    );
    fs::write(&manifest, flipped).unwrap();
    for cmd in ["lora-train", "dpo-train"] {
        let (code, _, stderr) = run_code(&[
            cmd,
            MISSING,
            "--out",
            out,
            "--cpu",
            "--optimizer=adamw",
            "--resume",
            resume.to_str().unwrap(),
        ]);
        assert_eq!(code, Some(2), "{stderr}");
        assert!(stderr.starts_with(&format!(
            "{cmd}: trainer_state.json: checkpoint_id mismatch"
        )));
        assert!(!stderr.contains("does not match checkpoint optimizer_kind"));
    }
}
