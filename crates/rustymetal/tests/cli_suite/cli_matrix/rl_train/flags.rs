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
