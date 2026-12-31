use super::Fixture;
use rustymetal::lora::checkpoint::peek_trainer_state_metadata;
use rustymetal::lora::{OPTIMIZER_STATE_FILE, WEIGHTS_FILE};
use rustymetal::{Device, safetensors::SafeTensors};
use std::fs;

const TRAIN: &[&str] = &[
    "--raw",
    "--steps=2",
    "--group-size=2",
    "--rollout-max-tokens=1",
    "--rollout-seed=77",
    "--max-group-attempts=1",
    "--save-trainer-state",
];

pub(super) fn check_span_count() {
    let f = Fixture::new("rl-reward-span-count");
    let baseline = f.root.join("no-spans");
    let at_cap = f.root.join("spans-1024");
    for (out, mode) in [(&baseline, "good"), (&at_cap, "spans-1024")] {
        let (code, _, err) = f.run(out, &f.command(mode), TRAIN);
        assert_eq!(code, Some(0), "{mode}: {err}");
        assert_eq!(peek_trainer_state_metadata(out).unwrap().completed_steps, 2);
    }
    // The optimizer checkpoint ID binds the judge command, which differs between runs.
    for file in [WEIGHTS_FILE, OPTIMIZER_STATE_FILE] {
        let expected = SafeTensors::open(baseline.join(file), Device::Cpu).unwrap();
        let actual = SafeTensors::open(at_cap.join(file), Device::Cpu).unwrap();
        assert_eq!(actual.tensors(), expected.tensors(), "{file}");
        for name in expected.names() {
            assert!(
                actual.raw_bytes(name).unwrap() == expected.raw_bytes(name).unwrap(),
                "1024 zero-delta spans changed {file} tensor {name}"
            );
        }
    }
    let requests = f.logs().len();
    assert_eq!(requests, 2);
    assert_eq!(fs::read(&f.starts).unwrap(), b"11");

    let out = f.root.join("spans-1025");
    let (code, _, err) = f.run(&out, &f.command("spans-1025"), TRAIN);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("invalid GS-CISPO reward payload"), "{err}");
    assert!(!err.contains("reward attempt"), "{err}");
    assert!(!err.contains("cohort committed"), "{err}");
    assert_eq!(f.logs().len(), requests + 1, "unexpected judge retry");
    assert_eq!(fs::read(&f.starts).unwrap(), b"111");
    assert!(!out.exists(), "oversized span list published output");
}

pub(super) fn check_component_weights() {
    let f = Fixture::new("rl-reward-component-weights");
    let command = f.command("components");
    let short_weights: Vec<_> = (0..63)
        .map(|i| format!("--component-weight=component-{i}=1"))
        .collect();
    let mut args = TRAIN.to_vec();
    args.extend(short_weights.iter().map(String::as_str));
    let key = "λ".repeat(64);
    assert_eq!(key.len(), 128);
    let at_cap = format!("--component-weight={key}=1");
    let long_key = format!("{key}x");
    assert_eq!(long_key.len(), 129);
    let overlong = format!("--component-weight={long_key}=1");

    let out = f.root.join("weights-64");
    let (code, _, err) = f.run(&out, &command, &[args.as_slice(), &[&at_cap]].concat());
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(
        peek_trainer_state_metadata(&out).unwrap().completed_steps,
        2
    );
    assert_eq!(f.logs().len(), 1);
    assert_eq!(fs::read(&f.starts).unwrap(), b"1");

    for (label, extra) in [
        ("key-129-bytes", &[overlong.as_str()][..]),
        (
            "weights-65",
            &[at_cap.as_str(), "--component-weight=extra=1"],
        ),
    ] {
        let out = f.root.join(label);
        let (code, _, err) = f.run(&out, &command, &[args.as_slice(), extra].concat());
        assert_eq!(code, Some(2), "{label}: {err}");
        assert_eq!(
            err,
            "rl-train: invalid --component-weight: expected unique KEY=WEIGHT entries, with at least one positive finite weight\n",
            "{label}"
        );
        assert_eq!(
            fs::read(&f.starts).unwrap(),
            b"1",
            "{label}: judge launched"
        );
        assert!(!out.exists(), "{label}: published output");
    }
}
