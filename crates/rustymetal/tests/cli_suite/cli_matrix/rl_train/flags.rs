use super::{Fixture, missing_projection};
use crate::run_code;
use std::fs;

pub(super) fn check_header_and_path_flags() {
    let f = Fixture::new("rl-flags");
    let model = f.model.to_str().unwrap();
    fs::copy(&f.data, f.root.join("--prompts.jsonl")).unwrap();
    for data in [
        &["--data", "--prompts.jsonl"][..],
        &["--data=--prompts.jsonl"][..],
    ] {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .current_dir(&*f.root)
            .args([
                "rl-train",
                model,
                "--cpu",
                "--raw",
                "--preflight-only",
                "--reward-cmd=test",
            ])
            .args(data)
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(0),
            "{data:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let out = f.root.join("out");
    let out_str = out.to_str().unwrap();
    let final_manifest = out.join(rustymetal::lora::TRAINER_STATE_FILE);
    let snapshot = out.join("checkpoints/step-000002");
    fs::create_dir_all(&snapshot).unwrap();
    fs::copy(&f.data, &final_manifest).unwrap();
    let step_adapter = snapshot.join(rustymetal::lora::WEIGHTS_FILE);
    fs::copy(&f.data, &step_adapter).unwrap();
    let hardlink = f.root.join("aliased-adapter");
    fs::hard_link(&step_adapter, &hardlink).unwrap();
    let data = f.data.to_str().unwrap();
    for (model, extra, flag) in [
        (
            model,
            &["--data", final_manifest.to_str().unwrap()][..],
            "--data",
        ),
        (
            model,
            &["--data", step_adapter.to_str().unwrap(), "--save-every=2"][..],
            "--data",
        ),
        (
            model,
            &["--data", hardlink.to_str().unwrap(), "--save-every=2"][..],
            "--data",
        ),
        (
            model,
            &[
                "--data",
                data,
                "--yield-on-file",
                final_manifest.to_str().unwrap(),
            ][..],
            "--yield-on-file",
        ),
        (
            model,
            &["--data", data, "--init-adapter", out_str][..],
            "--init-adapter",
        ),
        (
            final_manifest.to_str().unwrap(),
            &["--data", data][..],
            "MODEL",
        ),
    ] {
        let mut args = vec![
            "rl-train",
            model,
            "--out",
            out_str,
            "--cpu",
            "--raw",
            "--reward-cmd=test",
            "--preflight-only",
        ];
        args.extend_from_slice(extra);
        let (code, _, err) = run_code(&args);
        assert_eq!(code, Some(2), "{args:?}: {err}");
        assert_eq!(
            err,
            format!("rl-train: {flag} path overlaps a managed --out artifact\n")
        );
    }
    assert_eq!(
        fs::read(&final_manifest).unwrap(),
        fs::read(&f.data).unwrap()
    );
    assert!(!f.log.exists());

    let weights = f.model.join("model.safetensors");
    fs::write(&weights, missing_projection(&fs::read(&weights).unwrap())).unwrap();
    let out = f.root.join("unused");
    let mut args = vec![
        "rl-train",
        model,
        "--data",
        data,
        "--out",
        out.to_str().unwrap(),
        "--cpu",
        "--raw",
        "--targets=lm_head",
        "--reward-cmd=test",
    ];
    for skip in [false, true] {
        if skip {
            args.push("--skip-preflight");
        }
        let (code, _, err) = run_code(&args);
        assert_eq!(code, Some(2), "{err}");
        assert_eq!(
            err,
            "rl-train: target module \"lm_head\": adapters on the embedding or the output head are not supported\n"
        );
    }
    assert!(!out.exists());
}

#[cfg(unix)]
pub(super) fn check_reward_timeout_bounds() {
    let f = Fixture::new("rl-reward-timeout-bounds");
    let command = f.command("good");
    let out = f.root.join("out");
    for (ms, expected) in [("100", 0), ("600000", 0), ("600001", 2)] {
        let (code, _, err) = run_code(&[
            "rl-train",
            f.model.to_str().unwrap(),
            "--cpu",
            "--raw",
            "--data",
            f.data.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--preflight-only",
            "--reward-cmd",
            &command,
            "--reward-timeout-ms",
            ms,
        ]);
        assert_eq!(code, Some(expected), "timeout {ms} ms: {err}");
        if expected == 2 {
            assert_eq!(
                err,
                "rl-train: --reward-timeout-ms must be in [100, 600000]\n"
            );
        }
        assert!(!f.starts.exists(), "judge launched at {ms} ms");
        assert!(!out.exists(), "preflight published output at {ms} ms");
    }
}

#[cfg(unix)]
pub(super) fn check_concrete_input_paths() {
    use rustymetal::lora::{CONFIG_FILE, EMA_EXPORT_DIR, WEIGHTS_FILE};
    use std::os::unix::fs::symlink;

    let f = Fixture::new("rl-concrete-paths");
    let command = f.command("good");
    let started = &f.starts;
    let train = [
        "--raw",
        "--steps=4",
        "--group-size=2",
        "--rollout-max-tokens=1",
    ];
    let out = f.root.join("out");
    let base = f.model.join("model.safetensors");
    let original = fs::read(&base).unwrap();
    fs::create_dir(&out).unwrap();
    let final_weights = out.join(WEIGHTS_FILE);
    fs::rename(&base, &final_weights).unwrap();
    symlink(&final_weights, &base).unwrap();
    let (code, _, err) = f.run(&out, &command, &train);
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        "rl-train: MODEL path overlaps a managed --out artifact\n"
    );
    assert_eq!(fs::read(&base).unwrap(), original);
    assert!(base.is_symlink());
    assert!(!started.exists());

    // An index may choose a shard with no conventional model filename.
    let snapshot = out.join("checkpoints/step-000002");
    fs::create_dir_all(&snapshot).unwrap();
    let periodic_weights = snapshot.join(WEIGHTS_FILE);
    fs::rename(&final_weights, &periodic_weights).unwrap();
    fs::remove_file(&base).unwrap();
    let shard = f.model.join("part-one.safetensors");
    fs::hard_link(&periodic_weights, &shard).unwrap();
    let index = f.model.join("model.safetensors.index.json");
    fs::write(
        &index,
        r#"{"weight_map":{"model.embed_tokens.weight":"part-one.safetensors"}}"#,
    )
    .unwrap();
    let periodic = ["--save-every=2", "--keep-last-checkpoints=1"];
    let (code, _, err) = f.run(&out, &command, &[train.as_slice(), &periodic].concat());
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        "rl-train: MODEL path overlaps a managed --out artifact\n"
    );
    assert_eq!(fs::read(&periodic_weights).unwrap(), original);
    assert!(!started.exists());
    fs::remove_file(&index).unwrap();
    fs::rename(&shard, &base).unwrap();
    fs::remove_file(&periodic_weights).unwrap();

    // Neither the shard's name nor its final target lives under the checkpoint tree.
    let base_target = f.root.join("BASE.safetensors");
    let step_link = snapshot.join("base-link");
    let step_target = std::path::Path::new("../../../BASE.safetensors");
    fs::rename(&base, &base_target).unwrap();
    symlink(step_target, &step_link).unwrap();
    let alias = f.root.join("step-alias");
    symlink(&snapshot, &alias).unwrap();
    let parent_hop = std::path::Path::new("../step-alias/base-link");
    let outside = f.root.join("outside");
    fs::create_dir(&outside).unwrap();
    symlink(&base_target, outside.join("base-link")).unwrap();
    let managed_link = out.join(EMA_EXPORT_DIR);
    symlink(&outside, &managed_link).unwrap();
    let artifact_hop = managed_link.join("base-link");
    for (target, checkpoint_args) in [
        (step_link.as_path(), periodic.as_slice()),
        (parent_hop, periodic.as_slice()),
        (artifact_hop.as_path(), &[][..]),
    ] {
        symlink(target, &base).unwrap();
        let (code, _, err) = f.run(
            &out,
            &command,
            &[train.as_slice(), checkpoint_args].concat(),
        );
        assert_eq!(code, Some(2), "{err}");
        assert_eq!(
            err,
            "rl-train: MODEL path overlaps a managed --out artifact\n"
        );
        assert_eq!(fs::read_link(&base).unwrap(), target);
        assert_eq!(fs::read_link(&step_link).unwrap(), step_target);
        assert_eq!(fs::read(&base).unwrap(), original);
        assert!(!started.exists());
        fs::remove_file(&base).unwrap();
    }
    assert_eq!(fs::read_link(&managed_link).unwrap(), outside);
    fs::remove_file(&managed_link).unwrap();

    symlink("model.safetensors", &base).unwrap();
    let (code, _, err) = f.run(&out, &command, &train);
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(err, "rl-train: MODEL path exceeds 40 symlink hops\n");
    assert!(!started.exists());
    fs::remove_file(&base).unwrap();
    fs::rename(&base_target, &base).unwrap();

    // A pruned step can contain an input link that resolves outside the checkpoint tree.
    symlink(&f.data, snapshot.join("prompts.jsonl")).unwrap();
    let (code, _, err) = run_code(
        &[
            &[
                "rl-train",
                f.model.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                "--data",
                alias.join("prompts.jsonl").to_str().unwrap(),
                "--reward-cmd",
                &command,
                "--cpu",
                "--skip-preflight",
            ][..],
            &train,
            &periodic,
        ]
        .concat(),
    );
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        "rl-train: --data path overlaps a managed --out artifact\n"
    );
    assert!(snapshot.join("prompts.jsonl").is_symlink());
    assert!(!started.exists());

    let future_out = f.root.join("future-out");
    let future_step = f.root.join("future-step");
    symlink(future_out.join("checkpoints/step-000002"), &future_step).unwrap();
    let (code, _, err) = f.run(
        &future_out,
        &command,
        &[
            train.as_slice(),
            &periodic,
            &[
                "--yield-on-file",
                future_step.join("pause").to_str().unwrap(),
            ],
        ]
        .concat(),
    );
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        "rl-train: --yield-on-file path overlaps a managed --out artifact\n"
    );
    assert!(!future_out.exists());
    assert!(!started.exists());

    let nested = f.model.join("runs/trial");
    let (code, _, err) = f.run(&nested, &command, &[train.as_slice(), &periodic].concat());
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(fs::read(&base).unwrap(), original);
    assert!(nested.join("checkpoints/step-000002").is_dir());
    let launches = fs::read(started).unwrap();
    assert_eq!(launches, b"1");

    let init = f.root.join("init");
    fs::create_dir(&init).unwrap();
    fs::copy(nested.join(CONFIG_FILE), init.join(CONFIG_FILE)).unwrap();
    let nested_weights = nested.join(WEIGHTS_FILE);
    let adapter = fs::read(&nested_weights).unwrap();
    symlink(&nested_weights, init.join(WEIGHTS_FILE)).unwrap();
    let (code, _, err) = f.run(
        &nested,
        &command,
        &[
            train.as_slice(),
            &["--init-adapter", init.to_str().unwrap()],
        ]
        .concat(),
    );
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        "rl-train: --init-adapter path overlaps a managed --out artifact\n"
    );
    assert_eq!(fs::read(&nested_weights).unwrap(), adapter);
    assert_eq!(fs::read(started).unwrap(), launches);
}

#[cfg(unix)]
pub(super) fn check_resume_aliases(f: &Fixture, first: &std::path::Path, command: &str) {
    let logs = f.logs().len();
    let alias_out = f.root.join("resume-alias");
    let alias_resume = alias_out.join(rustymetal::lora::WEIGHTS_FILE);
    fs::create_dir_all(&alias_resume).unwrap();
    for name in [
        rustymetal::lora::CONFIG_FILE,
        rustymetal::lora::WEIGHTS_FILE,
        rustymetal::lora::TRAINER_STATE_FILE,
        rustymetal::lora::OPTIMIZER_STATE_FILE,
    ] {
        fs::copy(first.join(name), alias_resume.join(name)).unwrap();
    }
    let (code, _, err) = f.run(
        &alias_out,
        command,
        &[
            "--resume",
            alias_resume.to_str().unwrap(),
            "--preflight-only",
        ],
    );
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        "rl-train: --resume path overlaps a managed --out artifact\n"
    );
    assert_eq!(f.logs().len(), logs);

    let external_resume = f.root.join("external-resume");
    fs::create_dir(&external_resume).unwrap();
    for name in [
        rustymetal::lora::CONFIG_FILE,
        rustymetal::lora::WEIGHTS_FILE,
        rustymetal::lora::TRAINER_STATE_FILE,
    ] {
        fs::copy(first.join(name), external_resume.join(name)).unwrap();
    }
    let external_out = f.root.join("external-out");
    fs::create_dir(&external_out).unwrap();
    let output_optimizer = external_out.join(rustymetal::lora::OPTIMIZER_STATE_FILE);
    fs::copy(
        first.join(rustymetal::lora::OPTIMIZER_STATE_FILE),
        &output_optimizer,
    )
    .unwrap();
    let optimizer = fs::read(&output_optimizer).unwrap();
    let resume_optimizer = external_resume.join(rustymetal::lora::OPTIMIZER_STATE_FILE);
    for symlink in [true, false] {
        if symlink {
            std::os::unix::fs::symlink(&output_optimizer, &resume_optimizer).unwrap();
        } else {
            fs::hard_link(&output_optimizer, &resume_optimizer).unwrap();
        }
        let (code, _, err) = f.run(
            &external_out,
            command,
            &["--resume", external_resume.to_str().unwrap()],
        );
        assert_eq!(code, Some(2), "{err}");
        assert_eq!(
            err,
            "rl-train: --resume path overlaps a managed --out artifact\n"
        );
        assert_eq!(fs::read(&output_optimizer).unwrap(), optimizer);
        assert_eq!(f.logs().len(), logs);
        fs::remove_file(&resume_optimizer).unwrap();
    }
}
