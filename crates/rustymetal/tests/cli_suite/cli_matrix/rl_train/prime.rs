use super::{Fixture, Json, Path, fs, json, peek_trainer_state_metadata, refusal, run_code};
use rustymetal::lora::{CONFIG_FILE, OPTIMIZER_STATE_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};

const RUN: [&str; 6] = [
    "--raw",
    "--steps=6",
    "--group-size=2",
    "--rollout-max-tokens=3",
    "--rollout-temp=0.75",
    "--save-trainer-state",
];

pub(crate) fn reward_flags() {
    for (args, suffix) in [
        (
            &["--prm-adapter"][..],
            "--prm-adapter expects a PEFT adapter directory",
        ),
        (
            &["--prm-adapter="][..],
            "--prm-adapter expects a PEFT adapter directory",
        ),
        (
            &["--prm-adapter", "a", "--prm-adapter=b"][..],
            "--prm-adapter may be specified only once",
        ),
        (
            &["--prm-beta=0.1", "--prm-beta", "0.2"][..],
            "--prm-beta may be specified only once",
        ),
        (
            &["--prm-beta", "0.1"][..],
            "--prm-beta requires --prm-adapter",
        ),
        (
            &["--prm-adapter=prm"][..],
            "--prm-adapter requires an outcome reward provider",
        ),
        (&["--prm-batch-score"][..], "unknown flag --prm-batch-score"),
        (
            &["--prm-batch-score=yes"][..],
            "unknown flag --prm-batch-score",
        ),
    ] {
        refusal(args, suffix);
    }
    for value in ["", "0", "-0.0", "-0.1", "1e-45", "1e100", "inf", "NaN"] {
        let suffix = "--prm-beta must be a positive normal finite F32";
        refusal(&["--prm-beta", value], suffix);
        refusal(&[&format!("--prm-beta={value}")], suffix);
    }
    for alias in ["rl-train", "rl_train", "rl"] {
        let (code, help, stderr) = run_code(&[alias, "--help"]);
        assert_eq!(code, Some(0), "{stderr}");
        assert!(help.contains("--prm-adapter") && help.contains("--prm-beta"));
        assert!(!help.contains("--prm-batch-score"));
    }
}

fn start(f: &Fixture, dir: &Path) {
    let (code, _, stderr) = f.run(
        dir,
        &f.command("good"),
        &[&RUN[..], &["--max-steps-this-run=2"]].concat(),
    );
    assert_eq!(code, Some(0), "{stderr}");
}

fn fail(result: (Option<i32>, String, String), suffix: &str) {
    let (code, stdout, stderr) = result;
    assert_eq!(code, Some(2), "{stdout}\n{stderr}");
    assert_eq!(stderr, format!("rl-train: {suffix}\n"));
}

pub(crate) fn pre_mapping_identity() {
    let f = Fixture::new("prime-identity");
    let prm = f.root.join("prm");
    start(&f, &prm);
    fs::remove_file(&f.log).unwrap();
    fs::remove_file(prm.join(OPTIMIZER_STATE_FILE)).unwrap();
    let cmd = f.command("good");
    let model = f.model.to_str().unwrap();
    let prm_str = prm.to_str().unwrap();
    let args = [
        "rl-train",
        model,
        "--cpu",
        "--raw",
        "--data",
        f.data.to_str().unwrap(),
        "--reward-cmd",
        &cmd,
        "--preflight-only",
        "--prm-adapter",
        prm_str,
    ];
    let (code, stdout, stderr) = run_code(&args);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        stdout.contains("PRIME sequential_bytes=") && stdout.contains("requested_batch_bytes=")
    );
    assert!(!f.log.exists());
    let out = f.root.join("out");
    fail(
        f.run(&prm, &cmd, &["--prm-adapter", prm_str]),
        "--prm-adapter aliases a training output",
    );

    let state = prm.join(TRAINER_STATE_FILE);
    let state_bytes = fs::read(&state).unwrap();
    fs::remove_file(&state).unwrap();
    fail(
        run_code(&args),
        "--prm-adapter requires trainer_state.json provenance",
    );
    fs::write(&state, b"{}").unwrap();
    fail(
        run_code(&args),
        "--prm-adapter requires trainer_state.json provenance",
    );
    fs::write(&state, state_bytes).unwrap();

    for name in [CONFIG_FILE, WEIGHTS_FILE] {
        let path = prm.join(name);
        let bytes = fs::read(&path).unwrap();
        let mut changed = bytes.clone();
        changed.push(b' ');
        fs::write(&path, changed).unwrap();
        fail(
            run_code(&args),
            "PRM adapter contents do not match its provenance",
        );
        fs::write(&path, bytes).unwrap();
    }

    for name in ["tokenizer.json", "model.safetensors"] {
        let path = f.model.join(name);
        let bytes = fs::read(&path).unwrap();
        let mut changed = bytes.clone();
        let last = changed.len() - 1;
        changed[last] ^= 1;
        fs::write(&path, changed).unwrap();
        fail(
            run_code(&args),
            "PRM adapter provenance does not match the base model or tokenizer",
        );
        fs::write(&path, bytes).unwrap();
    }
    for (filename, key, val) in [
        ("explicit.gguf", "split.count", 2),
        ("secondary.gguf", "split.no", 1),
    ] {
        let path = f.root.join(filename);
        write_zero_tensor_gguf(&path, Some((key, val)));
        let mut split = args;
        split[1] = path.to_str().unwrap();
        fail(
            run_code(&split),
            "PRM scoring does not support split GGUF models",
        );
    }
    let first = f.root.join("split-00001-of-00002.gguf");
    let next = f.root.join("split-00002-of-00002.gguf");
    write_zero_tensor_gguf(&first, None);
    fs::write(next, []).unwrap();
    let mut split = args;
    split[1] = first.to_str().unwrap();
    fail(
        run_code(&split),
        "PRM scoring does not support split GGUF models",
    );
    assert!(!f.log.exists());
    assert!(!out.exists());

    use rustymetal::dpo::rl::prime::{DEFAULT_PRM_BETA, PrmInput};
    use rustymetal::{Device, Error};
    let retained = PrmInput::open(&prm, &f.model, DEFAULT_PRM_BETA, None).unwrap();
    let maps = rustymetal::weight_file_mappings_created();
    let tokenizer = f.model.join("tokenizer.json");
    let original = fs::read(&tokenizer).unwrap();
    fs::write(&tokenizer, b"{}").unwrap();
    let rejected =
        retained.with_model_inputs(|| rustymetal::nn::LlamaModel::load(&f.model, Device::Cpu));
    assert!(matches!(rejected, Err(Error::InvalidArgument(msg))
        if msg == "PRM adapter provenance does not match the base model or tokenizer"));
    assert_eq!(rustymetal::weight_file_mappings_created(), maps);
    fs::write(tokenizer, original).unwrap();

    let retained = PrmInput::open(&prm, &f.model, DEFAULT_PRM_BETA, None).unwrap();
    let model = retained
        .with_model_inputs(|| rustymetal::nn::LlamaModel::load(&f.model, Device::Cpu))
        .unwrap();
    let tensor_file = prm.join(WEIGHTS_FILE);
    let mut altered = fs::read(&tensor_file).unwrap();
    let last = altered.len() - 1;
    altered[last] ^= 1;
    fs::write(tensor_file, altered).unwrap();
    assert!(
        matches!(retained.load(&model, false), Err(Error::InvalidArgument(msg))
        if msg == "PRM adapter contents do not match its provenance")
    );
}

fn write_zero_tensor_gguf(path: &Path, meta: Option<(&str, u32)>) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(u64::from(meta.is_some()).to_le_bytes());
    if let Some((key, value)) = meta {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    fs::write(path, bytes).unwrap();
}

pub(crate) fn resume_contract() {
    let f = Fixture::new("prime-resume");
    let prm = f.root.join("prm");
    start(&f, &prm);
    let cmd = f.command("good");
    let prime = ["--prm-adapter", prm.to_str().unwrap()];
    let first = f.root.join("first");
    let full = f.root.join("full");
    let resumed = f.root.join("resumed");
    let (code, _, err) = f.run(
        &first,
        &cmd,
        &[&RUN[..], &prime, &["--max-steps-this-run=2"]].concat(),
    );
    assert_eq!(code, Some(0), "{err}");
    let saved = peek_trainer_state_metadata(&first).unwrap();
    let prm_identity = saved.rl_objective.unwrap().prm().unwrap().clone();
    assert_eq!(prm_identity.beta().to_bits(), 0.1f32.to_bits());
    let resume = ["--resume", first.to_str().unwrap()];
    fail(
        f.run(&resumed, &cmd, &resume),
        "PRIME --resume requires --prm-adapter <dir>",
    );
    fail(
        f.run(
            &resumed,
            &cmd,
            &[&resume[..], &prime, &["--prm-beta=0.2"]].concat(),
        ),
        "reward model identity does not match the checkpoint",
    );
    fail(
        f.run(
            &resumed,
            &cmd,
            &[
                "--resume",
                prm.to_str().unwrap(),
                "--prm-adapter",
                prm.to_str().unwrap(),
            ],
        ),
        "--prm-adapter cannot be enabled when resuming a checkpoint saved without PRIME",
    );

    let (code, _, err) = f.run(
        &full,
        &cmd,
        &[&RUN[..], &prime, &["--prm-beta=0.1"]].concat(),
    );
    assert_eq!(code, Some(0), "{err}");
    let moved = f.root.join("relocated-prm");
    fs::rename(&prm, &moved).unwrap();
    let relocated = ["--prm-adapter", moved.to_str().unwrap()];

    // Removing the nested record while retaining the saved ID is detected before the optimizer.
    let path = first.join(TRAINER_STATE_FILE);
    let original = fs::read_to_string(&path).unwrap();
    let mut outer = json::parse(&original)
        .unwrap()
        .as_object()
        .unwrap()
        .to_vec();
    let entry = outer
        .iter_mut()
        .find(|(key, _)| key == "rl_objective")
        .unwrap();
    let without_prm = entry
        .1
        .as_object()
        .unwrap()
        .iter()
        .filter(|(key, _)| key != "prm")
        .cloned()
        .collect();
    entry.1 = Json::Object(without_prm);
    fs::write(&path, Json::Object(outer).to_json()).unwrap();
    let (code, _, err) = f.run(&resumed, &cmd, &[&resume[..], &relocated].concat());
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("checkpoint_id mismatch"), "{err}");
    fs::write(path, original).unwrap();

    let (code, _, err) = f.run(&resumed, &cmd, &[&resume[..], &relocated].concat());
    assert_eq!(code, Some(0), "{err}");
    let yield_flag = f.root.join("yield-flag");
    fs::write(&yield_flag, []).unwrap();
    let yielded = f.root.join("yielded");
    let (code, _, err) = f.run(
        &yielded,
        &cmd,
        &[
            &resume[..],
            &relocated,
            &[
                "--yield-on-file",
                yield_flag.to_str().unwrap(),
                "--min-hold-secs=0",
            ],
        ]
        .concat(),
    );
    assert_eq!(code, Some(75), "{err}");
    let yield_state = peek_trainer_state_metadata(&yielded).unwrap();
    assert_eq!(yield_state.completed_steps, 4);
    assert_eq!(yield_state.rl_objective.unwrap().prm(), Some(&prm_identity));

    let from_yield = f.root.join("from-yield");
    let (code, _, err) = f.run(
        &from_yield,
        &cmd,
        &[&["--resume", yielded.to_str().unwrap()][..], &relocated].concat(),
    );
    assert_eq!(code, Some(0), "{err}");
    for name in [
        CONFIG_FILE,
        WEIGHTS_FILE,
        OPTIMIZER_STATE_FILE,
        TRAINER_STATE_FILE,
    ] {
        let expected = fs::read(full.join(name)).unwrap();
        assert_eq!(fs::read(resumed.join(name)).unwrap(), expected, "{name}");
        assert_eq!(fs::read(from_yield.join(name)).unwrap(), expected, "{name}");
    }
}
