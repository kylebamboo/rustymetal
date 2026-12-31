#![allow(clippy::unwrap_used)] // test code

#[path = "../../support/nb_lora_fixture.rs"]
mod fixture;
mod projection_headers;

use crate::{TmpPath, run_code};
use fixture::{D, TARGETS, columns, w0, write_bank, write_model};
use rustymetal::Dtype;
use rustymetal::lora::checkpoint::{SavedTrainPlan, peek_trainer_state_metadata};
use rustymetal::lora::{NB_LORA_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use std::fs;
use std::path::Path;

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn refused(args: &[&str], command: &str, suffix: &str) {
    let (code, _, stderr) = run_code(args);
    assert_eq!(code, Some(2), "{args:?}: {stderr}");
    assert_eq!(stderr, format!("{command}: {suffix}\n"), "{args:?}");
}

fn success(args: &[&str]) -> String {
    let (code, _, stderr) = run_code(args);
    assert_eq!(code, Some(0), "{args:?}: {stderr}");
    stderr
}

pub(super) fn flags() {
    let flags = [
        (
            "--null-basis",
            "bank",
            "--null-basis expects a bank file path",
        ),
        (
            "--null-basis-id",
            "0",
            "--null-basis-id expects an unsigned decimal integer in 0..=4294967295",
        ),
        (
            "--null-basis-mode",
            "direct",
            "--null-basis-mode must be direct or complement, got \"\"",
        ),
    ];
    for (flag, value, empty) in flags {
        for command in ["dpo-train", "dpo_train", "dpo"] {
            for args in [
                vec![command, flag, value],
                vec![command, &format!("{flag}={value}")],
            ] {
                refused(
                    &args,
                    "dpo-train",
                    &format!("{flag} is only supported by lora-train"),
                );
            }
        }
        for command in ["lora-train", "lora_train", "lora"] {
            refused(&[command, flag], "lora-train", empty);
            refused(&[command, &format!("{flag}=")], "lora-train", empty);
            refused(
                &[command, flag, value, &format!("{flag}=")],
                "lora-train",
                &format!("{flag} may be specified only once"),
            );
        }
    }
    for bank in [vec!["--null-basis", "-bank"], vec!["--null-basis=-bank"]] {
        let mut call = vec!["lora-train"];
        call.extend(bank);
        refused(&call, "lora-train", flags[0].2);
    }
    for id in ["-1", "+1", "1.0", "1,2", "4294967296", "١"] {
        refused(
            &["lora-train", &format!("--null-basis-id={id}")],
            "lora-train",
            flags[1].2,
        );
    }
    refused(
        &["lora-train", "--null-basis-mode=Direct"],
        "lora-train",
        "--null-basis-mode must be direct or complement, got \"Direct\"",
    );
    for args in [
        ["--null-basis-id=0", "--null-basis-mode=direct"],
        ["--null-basis-id=4294967295", "--null-basis-mode=complement"],
    ] {
        refused(
            &["lora-train", args[0], args[1]],
            "lora-train",
            "--null-basis-id and --null-basis-mode require --null-basis",
        );
    }
    for (args, label) in [
        (&["--dora"][..], "--dora"),
        (&["--ia3"], "--ia3"),
        (&["--init-adapter=x"], "--init-adapter"),
        (&["--wsp-patch=x"], "--wsp-patch"),
        (&["--max-lora-frob=1"], "--max-lora-frob"),
        (&["--train-norms"], "--train-norms"),
        (&["--train-lm-head"], "--train-lm-head"),
        (&["--modules-to-save=lm_head"], "--modules-to-save"),
        (&["--ema-decay=0.9"], "--ema-decay"),
        (&["--ema-start-step", "1"], "--ema-start-step"),
        (&["--ema-warmup-steps", "1"], "--ema-warmup-steps"),
        (&["--ema-update-every=1"], "--ema-update-every"),
        (&["--targets=Routed-Experts"], "--targets routed-experts"),
        (&["--optimizer=riemannion"], "--optimizer riemannion"),
        (&["--optimizer", "riemannion"], "--optimizer riemannion"),
    ] {
        let mut call = vec!["lora-train"];
        call.extend(args);
        call.push("--null-basis=missing");
        refused(
            &call,
            "lora-train",
            &format!("--null-basis cannot be combined with {label}"),
        );
    }
    refused(
        &["lora-train", "--null-basis", "missing"],
        "lora-train",
        "--null-basis requires explicit residual-input --targets on a fresh run",
    );
}

fn make_bank(path: &Path, model: &Path, entries: &[(u32, &[usize])], p: usize, replacement: bool) {
    write_bank(
        path,
        &w0(model),
        entries,
        p,
        &columns(p, replacement),
        Dtype::BF16,
    );
}

pub(super) fn headers_and_preflight() {
    let root = TmpPath::dir("cli_nb_headers", "fixture");
    let model = root.join("headers");
    let bank = root.join("basis.safetensors");
    write_model(&model, false);
    let admit = |target| {
        [
            "lora-train",
            "--cpu",
            "--raw",
            "--preflight-only",
            "--null-basis",
            s(&bank),
            "--targets",
            target,
            s(&model),
        ]
    };
    make_bank(&bank, &model, &[(u32::MAX, &[0, 1])], 4, false);
    success(&admit(TARGETS));
    for flags in [&["--optimizer=adamw"][..], &["--optimizer", "adamw"]] {
        let args = admit(TARGETS);
        let (command, rest) = args.split_first().unwrap();
        let mut explicit_adamw = vec![*command];
        explicit_adamw.extend_from_slice(flags);
        explicit_adamw.extend_from_slice(rest);
        success(&explicit_adamw);
    }
    let unopened_out = root.join("refused-adapter");
    let source_bank = model.join("basis.safetensors");
    fs::copy(&bank, &source_bank).unwrap();
    let check_in_place = |merged: &Path| {
        let suffix = format!(
            "refusing in-place checkpoint overwrite: out_dir ({}) resolves to src_dir ({})",
            merged.display(),
            model.display(),
        );
        let mut args = admit(TARGETS).to_vec();
        args[5] = s(&source_bank);
        args.extend(["--out", s(&unopened_out), "--save-merged", s(merged)]);
        refused(&args, "lora-train", &suffix);
        args.retain(|&arg| arg != "--preflight-only");
        args.push("--skip-preflight");
        refused(&args, "lora-train", &suffix);
        assert!(!unopened_out.exists());
    };
    check_in_place(&model);
    #[cfg(unix)]
    {
        let model_alias = root.join("model-alias");
        std::os::unix::fs::symlink(&model, &model_alias).unwrap();
        check_in_place(&model_alias);
    }
    let mut low_mem = admit(TARGETS).to_vec();
    low_mem.push("--low-mem");
    assert!(success(&low_mem).contains(" + pool 0.2 GiB"));
    let mut loop_args = admit(TARGETS).to_vec();
    loop_args.push("--loop-aux-exit-weight=0.1");
    refused(
        &loop_args,
        "lora-train",
        "--loop-aux-exit-weight 0.1 requires a single-span looped model with num_passes >= 2 (found 0 span(s))",
    );
    for (target, path) in [
        ("o_proj", "self_attn.o_proj"),
        ("down_proj", "mlp.down_proj"),
    ] {
        refused(
            &admit(target),
            "lora-train",
            &format!(
                "target model.layers.0.{path} has no matching null-basis entry (residual-input trunk layers only in Slice 1)"
            ),
        );
    }
    refused(
        &admit("unmatched"),
        "lora-train",
        "no residual-input LoRA targets matched",
    );
    let mut args = admit("q_proj").to_vec();
    args.push("--null-basis-id=0");
    refused(
        &args,
        "lora-train",
        "--null-basis-id 0 is not present in the bank",
    );
    make_bank(&bank, &model, &[(0, &[0]), (u32::MAX, &[0, 1])], 4, false);
    refused(
        &admit("q_proj"),
        "lora-train",
        "--null-basis-id is required when the bank has more than one entry",
    );
    args.pop();
    args.push("--null-basis-id=4294967295");
    success(&args);

    make_bank(&bank, &model, &[(0, &[0])], 4, false);
    let mut args = admit("model.layers.0.self_attn.q_proj").to_vec();
    args.push("--layers=1");
    success(&args);
    args[7] = "q_proj";
    refused(
        &args,
        "lora-train",
        "target model.layers.1.self_attn.q_proj has no matching null-basis entry (residual-input trunk layers only in Slice 1)",
    );
    make_bank(&bank, &model, &[(0, &[])], 4, false);
    refused(
        &admit("q_proj"),
        "lora-train",
        "subspace bank hook_point must be trunk_layers",
    );
    make_bank(&bank, &model, &[(0, &[0, 1])], D, false);
    refused(
        &admit("q_proj"),
        "lora-train",
        "layer 0 protected rank 32 leaves empty or rank-deficient null-space (hidden_size=32)",
    );
    let mut args = admit("q_proj").to_vec();
    args.push("--null-basis-mode=direct");
    success(&args);

    make_bank(&bank, &model, &[(0, &[0, 1])], 4, false);
    let out = root.join("out");
    fs::create_dir(&out).unwrap();
    fs::hard_link(&bank, out.join(NB_LORA_STATE_FILE)).unwrap();
    let mut args = admit("q_proj").to_vec();
    args.extend(["--out", s(&out)]);
    refused(
        &args,
        "lora-train",
        "--null-basis bank aliases a training or merged output file",
    );
    fs::remove_file(out.join(NB_LORA_STATE_FILE)).unwrap();
    let merged = root.join("merged");
    fs::create_dir(&merged).unwrap();
    let mut merged_args = admit("q_proj").to_vec();
    merged_args.extend(["--save-merged", s(&merged)]);
    for name in [
        "processor_config.json",
        "Processor_Config.JSON",
        ".MODEL.SAFETENSORS.TMP-1234",
    ] {
        let alias = merged.join(name);
        fs::hard_link(&bank, &alias).unwrap();
        refused(
            &merged_args,
            "lora-train",
            "--null-basis bank aliases a training or merged output file",
        );
        fs::remove_file(alias).unwrap();
    }

    #[cfg(unix)]
    {
        let symlink = out.join(WEIGHTS_FILE);
        std::os::unix::fs::symlink(&bank, &symlink).unwrap();
        refused(
            &args,
            "lora-train",
            "--null-basis bank aliases a training or merged output file",
        );
        fs::remove_file(symlink).unwrap();

        let fifo = root.join("bank.fifo");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success()
        );
        let mut fifo_args = admit("q_proj");
        fifo_args[5] = s(&fifo);
        refused(
            &fifo_args,
            "lora-train",
            &format!(
                "invalid --null-basis bank: {}: expected a regular subspace bank file",
                fifo.display()
            ),
        );
    }

    projection_headers::check(&root, &bank, &out);

    let bad_bank = root.join("bad.safetensors");
    write_bank(
        &bad_bank,
        &w0(&model),
        &[(0, &[0, 1])],
        4,
        &[0.0; D * 4],
        Dtype::F32,
    );
    refused(
        &[
            "lora-train",
            "--cpu",
            "--raw",
            "--skip-preflight",
            "--null-basis",
            s(&bad_bank),
            "--targets=q_proj",
            "--out",
            s(&out),
            s(&model),
        ],
        "lora-train",
        "layer 0 protected rank 4 leaves empty or rank-deficient null-space (hidden_size=32)",
    );
    let huge = root.join("overlarge.safetensors");
    fs::File::create(&huge)
        .unwrap()
        .set_len((256 << 20) + 1)
        .unwrap();
    let mut args = admit("q_proj");
    args[5] = s(&huge);
    refused(
        &args,
        "lora-train",
        "invalid --null-basis bank: subspace bank: file exceeds 256 MiB",
    );

    let packed =
        rustymetal::Array::from_slice(&vec![0.0; 2 * D * D], &[2, D, D], rustymetal::Device::Cpu)
            .unwrap();
    rustymetal::safetensors::save(
        model.join("model.safetensors"),
        &[("model.layers.0.mlp.gate_proj.weight", &packed)],
        &[],
    )
    .unwrap();
    make_bank(&bank, &model, &[(0, &[1])], 4, false);
    refused(
        &admit("o_proj,gate_proj"),
        "lora-train",
        "packed 3-D MoE expert targets are unsupported",
    );
}

pub(super) fn resume_contract() {
    let root = TmpPath::dir("cli_nb_resume", "fixture");
    let model = root.join("model");
    let bank = root.join("basis.safetensors");
    let other = root.join("replacement.safetensors");
    let out = root.join("checkpoint");
    let second = root.join("resumed");
    let data = root.join("data.jsonl");
    fs::write(&data, "{\"prompt\":\"a\",\"response\":\"bcdef\"}\n").unwrap();
    write_model(&model, true);
    make_bank(&bank, &model, &[(0, &[0, 1])], 4, false);
    make_bank(&other, &model, &[(0, &[0, 1])], 4, true);
    let mut fresh = vec![
        "lora-train",
        "--cpu",
        "--raw",
        "--skip-preflight",
        "--steps=4",
        "--max-steps-this-run=2",
        "--save-every=1",
        "--targets",
        TARGETS,
        "--rank=4",
        "--data",
        s(&data),
        "--out",
        s(&out),
        s(&model),
    ];
    fresh.extend(["--null-basis", s(&bank)]);
    success(&fresh);
    assert!(out.join(NB_LORA_STATE_FILE).is_file());
    assert!(
        out.join("checkpoints/step-000001")
            .join(NB_LORA_STATE_FILE)
            .is_file()
    );
    let yield_on = root.join("yield-on");
    fs::write(&yield_on, b"yield").unwrap();
    let yielded = root.join("yielded");
    let (code, _, stderr) = run_code(&[
        "lora-train",
        "--cpu",
        "--raw",
        "--skip-preflight",
        "--steps=4",
        "--targets",
        TARGETS,
        "--data",
        s(&data),
        "--out",
        s(&yielded),
        "--yield-on-file",
        s(&yield_on),
        "--min-hold-secs=0",
        "--null-basis",
        s(&bank),
        s(&model),
    ]);
    assert_eq!(code, Some(75), "{stderr}");
    assert!(yielded.join(NB_LORA_STATE_FILE).is_file());
    let st = peek_trainer_state_metadata(&out).unwrap();
    let manifest = out.join(TRAINER_STATE_FILE);
    let mut ema_state = st.clone();
    ema_state.ema = Some(rustymetal::lora::checkpoint::EmaCheckpointState {
        decay_bits: 0.9_f32.to_bits(),
        start_step: 1,
        updates: 2,
        ema_payload_sha256: "0".repeat(64),
    });
    fs::write(&manifest, ema_state.to_json()).unwrap();
    refused(
        &[
            "lora-train",
            "--cpu",
            "--preflight-only",
            "--skip-preflight",
            "--resume",
            s(&out),
            "--null-basis",
            s(&bank),
            s(&model),
        ],
        "lora-train",
        "invalid NB-LoRA checkpoint: NB-LoRA cannot be combined with Tail-EMA",
    );
    fs::write(&manifest, st.to_json()).unwrap();
    let mut resume = vec![
        "lora-train",
        "--cpu",
        "--skip-preflight",
        "--resume",
        s(&out),
        "--data",
        s(&data),
        "--out",
        s(&second),
        s(&model),
    ];
    refused(
        &resume,
        "lora-train",
        "NB-LoRA --resume requires --null-basis <bank>",
    );
    refused(
        &[
            "dpo-train",
            "--cpu",
            "--loss",
            "token-weighted",
            "--resume",
            s(&out),
            "--out",
            s(&second),
            "/nonexistent/model",
        ],
        "dpo-train",
        "--resume does not support NB-LoRA checkpoints; use the folded adapter with --init-adapter",
    );
    refused(
        &[
            "dpo-train",
            "--cpu",
            "--resume",
            s(&out),
            "--out",
            s(&second),
            "/nonexistent/model",
        ],
        "dpo-train",
        "--resume does not support NB-LoRA checkpoints; use the folded adapter with --init-adapter",
    );

    // Missing unselected weights make mapping the replacement model useless; metadata-only
    // validation can still resolve all selected projections and check the checkpoint sidecar.
    write_model(&model, false);
    make_bank(&other, &model, &[(0, &[0, 1])], 4, true);
    success(&[
        "lora-train",
        "--cpu",
        "--preflight-only",
        "--skip-preflight",
        "--data",
        s(&data),
        "--resume",
        s(&out),
        "--null-basis",
        s(&other),
        s(&model),
    ]);
    resume.extend(["--null-basis", s(&other)]);
    let (code, _, err) = run_code(&resume);
    assert_eq!(code, Some(2), "{err}");
    assert!(
        err.starts_with(&format!(
            "lora-train: NB-LoRA basis mismatch (checkpoint {}, current ",
            st.nb_lora.unwrap().basis_sha256
        )),
        "{err}"
    );
    assert!(
        err.ends_with(
            "); pass the matching --null-basis or use --init-adapter without --null-basis\n"
        ),
        "{err}"
    );
    assert!(!second.exists());

    write_model(&model, true);
    *resume.last_mut().unwrap() = s(&bank);
    success(&resume);
    assert!(second.join(NB_LORA_STATE_FILE).is_file());
    assert_eq!(
        peek_trainer_state_metadata(&second)
            .unwrap()
            .completed_steps,
        4
    );
    let folded = root.join("folded");
    fs::create_dir(&folded).unwrap();
    for name in [WEIGHTS_FILE, "adapter_config.json"] {
        fs::copy(out.join(name), folded.join(name)).unwrap();
    }
    let warm = root.join("warm");
    success(&[
        "lora-train",
        "--cpu",
        "--raw",
        "--skip-preflight",
        "--init-adapter",
        s(&folded),
        "--steps=1",
        "--save-trainer-state",
        "--data",
        s(&data),
        "--out",
        s(&warm),
        s(&model),
    ]);
    let pref_data = root.join("pref.jsonl");
    fs::write(
        &pref_data,
        "{\"prompt\":\"a\",\"chosen\":\"bc\",\"rejected\":\"de\"}\n",
    )
    .unwrap();
    let pref_out = root.join("pref");
    success(&[
        "dpo-train",
        "--loss=simpo",
        "--cpu",
        "--raw",
        "--skip-preflight",
        "--init-adapter",
        s(&folded),
        "--steps=1",
        "--data",
        s(&pref_data),
        "--out",
        s(&pref_out),
        s(&model),
    ]);
    assert!(!pref_out.join(NB_LORA_STATE_FILE).exists());
    assert!(!warm.join(NB_LORA_STATE_FILE).exists());
    assert!(warm.join(TRAINER_STATE_FILE).exists());
    refused(
        &[
            "lora-train",
            "--cpu",
            "--resume",
            s(&warm),
            "--null-basis",
            s(&bank),
            "--out",
            s(&second),
            s(&model),
        ],
        "lora-train",
        "--null-basis cannot be enabled when resuming a checkpoint saved without NB-LoRA",
    );
}

#[test]
fn nb_lora_sac_preflight_and_resume() {
    let root = TmpPath::dir("cli_nb_sac", "fixture");
    let model = root.join("model");
    let bank = root.join("basis.safetensors");
    let out = root.join("checkpoint");
    let resumed = root.join("resumed");
    let data = root.join("data.jsonl");
    fs::write(&data, "{\"prompt\":\"a\",\"response\":\"bcdef\"}\n").unwrap();
    write_model(&model, false);
    make_bank(&bank, &model, &[(0, &[0, 1])], 4, false);
    let common = [
        "lora-train",
        "--cpu",
        "--raw",
        "--data",
        s(&data),
        "--null-basis",
        s(&bank),
        s(&model),
    ];
    let mut fresh = common.to_vec();
    fresh.extend(["--sac", "--targets", TARGETS, "--out", s(&out), "--preflight-only"]);
    success(&fresh);
    assert!(!out.exists());

    write_model(&model, true);
    make_bank(&bank, &model, &[(0, &[0, 1])], 4, false);
    fresh.pop();
    fresh.extend(["--steps=2", "--max-steps-this-run=1"]);
    success(&fresh);
    let saved = peek_trainer_state_metadata(&out).unwrap();
    assert_eq!(saved.train_plan, Some(SavedTrainPlan::Sac));

    let mut resume = common.to_vec();
    resume.extend(["--resume", s(&out), "--out", s(&resumed), "--preflight-only"]);
    success(&resume);
    assert!(!resumed.exists());
    resume.pop();
    success(&resume);
    let saved = peek_trainer_state_metadata(&resumed).unwrap();
    assert_eq!(saved.train_plan, Some(SavedTrainPlan::Sac));
    assert_eq!(saved.completed_steps, 2);
    assert!(resumed.join(NB_LORA_STATE_FILE).is_file());
}
