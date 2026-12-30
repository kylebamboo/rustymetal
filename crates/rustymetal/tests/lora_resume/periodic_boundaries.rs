use crate::inkling2_and_quant::write_synth_inkling2_loop_gguf;
use crate::{TmpPath, alloc_guard};
use rustymetal::lora::checkpoint::{
    CHECKPOINTS_DIR, LATEST_CHECKPOINT_FILE, LatestCheckpoint, PeriodicCheckpointConfig,
    SaveReason, read_latest_checkpoint, save_periodic_checkpoint, write_latest_checkpoint,
};
use rustymetal::lora::{CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use rustymetal::{Error, json};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;

#[test]
fn periodic_reads_and_preload_refuse_dangling_destination_components() {
    let tmp = TmpPath::dir("periodic-checkpoint", "dangling");
    let real_out = tmp.join("out");
    let checkpoints = real_out.join(CHECKPOINTS_DIR);
    fs::create_dir(&real_out).unwrap();
    let absent = tmp.join("missing");
    let latest = checkpoints.join(LATEST_CHECKPOINT_FILE);
    symlink(&absent, tmp.join("alias")).unwrap();
    symlink(&absent, &checkpoints).unwrap();
    let nested = tmp.join("existing");
    fs::create_dir(&nested).unwrap();
    // A real parent component followed by '..' must still leave the final symlink visible.
    let aliased = nested.join("../alias/.");
    for path in [&aliased, &real_out] {
        for err in [
            PeriodicCheckpointConfig::validate_destination_preload(path).unwrap_err(),
            read_latest_checkpoint(path).unwrap_err(),
        ] {
            assert!(
                matches!(err, Error::InvalidArgument(s) if s.contains("unsafe directory or symlink"))
            );
        }
    }
    fs::remove_file(&checkpoints).unwrap();
    fs::create_dir(&checkpoints).unwrap();
    symlink(&absent, &latest).unwrap();
    for err in [
        PeriodicCheckpointConfig::validate_destination_preload(&real_out).unwrap_err(),
        read_latest_checkpoint(&real_out).unwrap_err(),
    ] {
        assert!(matches!(err, Error::InvalidArgument(s) if s.contains("unsafe file or symlink")));
    }
    assert!(!absent.exists());
    assert_eq!(fs::read_link(latest).unwrap(), absent);
}

#[test]
fn stale_partial_staging_does_not_shadow_a_new_commit_or_latest_recovery() {
    let out = TmpPath::dir("periodic-checkpoint", "stale-staging");
    let checkpoints = out.join(CHECKPOINTS_DIR);
    let stale = checkpoints.join(".tmp-step-000004-1-0");
    fs::create_dir_all(&stale).unwrap();
    fs::write(stale.join(TRAINER_STATE_FILE), b"{").unwrap();
    let latest = LatestCheckpoint {
        completed_steps: 2,
        total_steps: 6,
        path: "checkpoints/step-000002".into(),
        save_reason: SaveReason::PeriodicStep,
    };
    write_latest_checkpoint(&out, &latest).unwrap();
    assert_eq!(read_latest_checkpoint(&out).unwrap(), latest);

    // The staging function validates regular files before publication.
    let files = [
        TRAINER_STATE_FILE,
        OPTIMIZER_STATE_FILE,
        CONFIG_FILE,
        WEIGHTS_FILE,
    ];
    let write_staged_files = |stage: &Path| {
        assert_ne!(stage, stale);
        for file in files {
            fs::write(stage.join(file), file.as_bytes()).unwrap();
        }
        Ok(())
    };
    let sidecar = "loop_depth_ref.json";
    let err = save_periodic_checkpoint(&out, 3, 6, Some(1), &[sidecar], |stage| {
        write_staged_files(stage)?;
        symlink(stale.join(TRAINER_STATE_FILE), stage.join(sidecar)).unwrap();
        Ok(())
    })
    .unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(s) if s.contains("unsafe file or symlink") && s.contains(sidecar))
    );
    assert!(!checkpoints.join("step-000003").exists());
    assert_eq!(read_latest_checkpoint(&out).unwrap(), latest);
    assert_eq!(fs::read_dir(&checkpoints).unwrap().count(), 2);

    let pointer = checkpoints.join(LATEST_CHECKPOINT_FILE);
    let json::Json::Object(mut fields) = json::parse(&latest.to_json()).unwrap() else {
        panic!("latest checkpoint must serialize to an object");
    };
    let (_, version) = fields.iter_mut().find(|(key, _)| key == "version").unwrap();
    *version = json::Json::from_u64(2);
    fs::write(&pointer, json::Json::Object(fields).to_json()).unwrap();
    assert!(matches!(
        read_latest_checkpoint(&out),
        Err(Error::Format(s)) if s.contains("unsupported version 2"),
    ));

    let committed = save_periodic_checkpoint(&out, 4, 6, Some(1), &[], write_staged_files).unwrap();
    let step = checkpoints.join("step-000004");
    assert!(committed.pruned_steps.is_empty());
    assert_eq!(
        read_latest_checkpoint(&out).unwrap(),
        LatestCheckpoint {
            completed_steps: 4,
            path: "checkpoints/step-000004".into(),
            ..latest
        }
    );
    for file in files {
        assert_eq!(fs::read(step.join(file)).unwrap(), file.as_bytes());
    }
    assert_eq!(fs::read(stale.join(TRAINER_STATE_FILE)).unwrap(), b"{");
    assert_eq!(fs::read_dir(&checkpoints).unwrap().count(), 3);
}

#[test]
fn corrupt_snapshot_baseline_refuses_resume_even_with_valid_parent_baseline() {
    let _guard = alloc_guard();
    let tmp = TmpPath::dir("periodic-checkpoint", "corrupt-baseline");
    let model = tmp.join("loop.gguf");
    let data = tmp.join("examples.jsonl");
    let original = tmp.join("original");
    write_synth_inkling2_loop_gguf(&model);
    fs::write(
        &data,
        concat!(
            r#"{"prompt":"<|message_user|><|content_text|>","response":"<|message_model|><|content_text|><|content_model_end_sampling|>"}"#,
            "\n"
        ),
    ).unwrap();
    let common = [
        "lora-train",
        "--cpu",
        "--raw",
        "--skip-preflight",
        "--loop-depth-eval-jsonl",
        data.to_str().unwrap(),
        "--loop-depth-eval-every=3",
        "--loop-depth-max-drift=10.0",
        "--loop-depth-min-final-gain=-100.0",
        "--data",
        data.to_str().unwrap(),
    ];
    let cmd = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(common)
            .args(args)
            .arg(&model)
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let (code, err) = cmd(&[
        "--steps=4",
        "--save-every=2",
        "--rank=2",
        "--alpha=4",
        "--lr=1e-4",
        "--seed=9",
        "--out",
        original.to_str().unwrap(),
    ]);
    assert_eq!(code, Some(0), "{err}");
    let snapshot = original.join(CHECKPOINTS_DIR).join("step-000002");
    let baseline = snapshot.join("loop_depth_ref.json");
    let parent_baseline = fs::read(original.join("loop_depth_ref.json")).unwrap();
    let saved = fs::read_to_string(&baseline).unwrap();
    let restored = tmp.join("restore");
    let resume = [
        "--resume",
        snapshot.to_str().unwrap(),
        "--out",
        restored.to_str().unwrap(),
    ];
    for (content, diagnostic) in [
        ("{", "malformed"),
        (
            r#"{"ref_nlls":[1,2,3],"ref_nlls_bits":[0]}"#,
            "ref_nlls_bits has 1 entries",
        ),
        (
            r#"{"ref_nlls":[1,2,3],"ref_nlls_bits":[2143289344,0,0]}"#,
            "non-finite entry in \"ref_nlls_bits\"",
        ),
    ] {
        fs::write(&baseline, content).unwrap();
        let (code, err) = cmd(&resume);
        assert_eq!(code, Some(2), "{content}: {err}");
        assert!(
            err.contains("loop_depth_ref.json") && err.contains(diagnostic),
            "{err}"
        );
        assert!(!restored.join(TRAINER_STATE_FILE).exists(), "{err}");
        assert_eq!(
            fs::read(original.join("loop_depth_ref.json")).unwrap(),
            parent_baseline
        );
    }

    // The exact bit array is authoritative when decimal display values disagree.
    let json::Json::Object(mut fields) = json::parse(&saved).unwrap() else {
        panic!("saved loop-depth baseline must be an object");
    };
    let (_, display) = fields
        .iter_mut()
        .find(|(key, _)| key == "ref_nlls")
        .unwrap();
    *display = json::parse("[1000,2000,3000]").unwrap();
    fs::write(&baseline, json::Json::Object(fields).to_json()).unwrap();
    let (code, err) = cmd(&resume);
    assert_eq!(code, Some(0), "{err}");
    let restored_baseline = fs::read_to_string(restored.join("loop_depth_ref.json")).unwrap();
    assert_eq!(
        json::parse(&restored_baseline)
            .unwrap()
            .get("ref_nlls_bits"),
        json::parse(&saved).unwrap().get("ref_nlls_bits"),
    );
    assert_eq!(
        fs::read(restored.join(OPTIMIZER_STATE_FILE)).unwrap(),
        fs::read(original.join(OPTIMIZER_STATE_FILE)).unwrap(),
    );
}
