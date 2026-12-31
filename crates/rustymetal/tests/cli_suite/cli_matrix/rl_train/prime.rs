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
        (
            &["--prm-adapter", "--prm-batch-score", "--help"][..],
            "--prm-adapter expects a PEFT adapter directory",
        ),
        (
            &["--prm-adapter=-fixture"][..],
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
    let f = Fixture::new("prime-orphan-beta");
    fail(
        run_code(&[
            "rl-train",
            "--prm-beta=0.1",
            "--out",
            f.data.to_str().unwrap(),
        ]),
        "--prm-beta requires --prm-adapter",
    );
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
    // Unsupported topology and invalid layer selection must win over missing
    // weight payloads or a digest mismatch.
    let config = f.model.join("config.json");
    let original_config = fs::read_to_string(&config).unwrap();
    let weight = f.model.join("model.safetensors");
    let held = f.root.join("held.safetensors");
    fs::rename(&weight, &held).unwrap();
    fs::write(
        &config,
        original_config.replace("\"qwen3\"", "\"unsupported-prime\""),
    )
    .unwrap();
    let (code, _, stderr) = run_code(&args);
    assert_eq!(code, Some(2), "{stderr}");
    assert!(stderr.contains("unsupported"), "{stderr}");
    assert!(!stderr.contains("provenance does not match"), "{stderr}");
    fs::write(&config, original_config).unwrap();
    fs::rename(&held, &weight).unwrap();
    let payload = fs::read(&weight).unwrap();
    let mut drifted = payload.clone();
    *drifted.last_mut().unwrap() ^= 1;
    fs::write(&weight, drifted).unwrap();
    let (code, _, stderr) = run_code(&[args.as_slice(), &["--layers=1024"]].concat());
    assert_eq!(code, Some(2), "{stderr}");
    assert!(
        stderr.contains("layer") && !stderr.contains("provenance"),
        "{stderr}"
    );
    fs::write(&weight, payload).unwrap();

    #[cfg(unix)]
    {
        fs::rename(&weight, &held).unwrap();
        std::os::unix::fs::symlink(&held, &weight).unwrap();
        fail(
            run_code(&args),
            "PRM adapter provenance does not match the base model or tokenizer",
        );
        fs::remove_file(&weight).unwrap();
        fs::rename(&held, &weight).unwrap();
    }

    // Add and remove a shard inside the verified topology check. Both inventory
    // snapshots match, so the dtype header open must surface the identity error.
    use rustymetal::dpo::rl::prime::{DEFAULT_PRM_BETA, PrmInput};
    use rustymetal::lora::train_probe::headers::inspect_train_header;
    use rustymetal::{Device, Error};
    let extra_shard = f.model.join("unexpected.safetensors");
    let maps = rustymetal::weight_file_mappings_created();
    let rejected = PrmInput::open_with_model_check(&prm, &f.model, DEFAULT_PRM_BETA, None, || {
        fs::copy(&weight, &extra_shard).unwrap();
        let checked = inspect_train_header(&f.model, false).map(|_| ());
        fs::remove_file(&extra_shard).unwrap();
        checked
    });
    assert!(matches!(rejected, Err(Error::InvalidArgument(msg))
        if msg == "PRM adapter provenance does not match the base model or tokenizer"));
    assert_eq!(rustymetal::weight_file_mappings_created(), maps);
    assert!(!f.log.exists());

    let forced = [args.as_slice(), &["--rank=4294967295"]].concat();
    let suffix = "PRM scoring exceeds the available memory budget";
    let forced_output = run_code(&forced);
    assert!(
        forced_output.1.contains("PRIME sequential_bytes=")
            && forced_output
                .1
                .contains("requested_batch_bytes=unavailable")
            && forced_output
                .1
                .contains("requested_batch_host_bytes=unavailable"),
        "{forced_output:?}"
    );
    fail(forced_output, suffix);
    let start_marker = f.root.join("judge-started");
    let startup_probe = f.root.join("startup-probe.py");
    fs::write(
        &startup_probe,
        "import pathlib, sys\npathlib.Path(sys.argv[1]).touch()\n",
    )
    .unwrap();
    let startup_command = format!(
        "python3 '{}' '{}'",
        startup_probe.display(),
        start_marker.display()
    );
    let mut forced_train = [
        &forced[1..8],
        &forced[9..],
        &["--out", out.to_str().unwrap()],
    ]
    .concat();
    forced_train[6] = &startup_command;
    let maps = rustymetal::weight_file_mappings_created();
    let err =
        crate::rl_train_bin::support::run(forced_train.iter().map(ToString::to_string).collect());
    assert!(matches!(err, Err(rustymetal::Error::InvalidArgument(msg)) if msg == suffix));
    assert_eq!(rustymetal::weight_file_mappings_created(), maps);
    assert!(!start_marker.exists());
    let (code, _, stderr) = run_code(&[forced.as_slice(), &["--skip-preflight"]].concat());
    assert_eq!(code, Some(0), "{stderr}");
    assert!(!f.log.exists());

    // A supported single GGUF uses the same digest domain from save through
    // detached PRIME admission and load.
    let gguf = f.root.join("single.gguf");
    crate::prime_gguf::write(&gguf).unwrap();
    let mut gguf_args = args;
    gguf_args[1] = gguf.to_str().unwrap();
    let gguf_prm = f.root.join("gguf-prm");
    let gguf_prm_str = gguf_prm.to_str().unwrap();
    let (code, _, stderr) = run_code(
        &[
            &gguf_args[..8],
            &RUN[1..],
            &[
                "--out",
                gguf_prm_str,
                "--max-steps-this-run=2",
                "--skip-preflight",
            ],
        ]
        .concat(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    fs::remove_file(&f.log).unwrap();
    gguf_args[10] = gguf_prm_str;
    let (code, stdout, stderr) = run_code(&gguf_args);
    assert_eq!(code, Some(0), "{stderr}");
    assert!(stdout.contains("PRIME sequential_bytes="), "{stdout}");
    assert!(!f.log.exists());
    let gguf_out = f.root.join("gguf-out");
    let (code, _, stderr) = run_code(
        &[
            &gguf_args[..8],
            &gguf_args[9..],
            &RUN[1..],
            &[
                "--out",
                gguf_out.to_str().unwrap(),
                "--max-steps-this-run=2",
                "--skip-preflight",
            ],
        ]
        .concat(),
    );
    assert_eq!(code, Some(0), "{stderr}");
    assert!(
        peek_trainer_state_metadata(&gguf_out)
            .unwrap()
            .rl_objective
            .unwrap()
            .prm()
            .is_some()
    );
    fs::remove_file(&f.log).unwrap();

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
    // The direct library load uses the same PRM-only diagnostics without the CLI prefix.
    use rustymetal::dpo::rl::{RlTrainer, prime::PrmInput};
    use rustymetal::lora::checkpoint::ResumeExpectations;
    use rustymetal::{Device, Error};
    let saved_prime = peek_trainer_state_metadata(&first).unwrap();
    let plain_state = peek_trainer_state_metadata(&prm).unwrap();
    let expect = ResumeExpectations::new(
        plain_state.base_model_sha256.clone(),
        plain_state.tokenizer_sha256.clone(),
        plain_state.dataset_sha256.clone(),
        plain_state.dataset_len,
    );
    let objective = saved_prime.rl_objective.unwrap();
    let plain = plain_state.rl_objective.unwrap();
    let retained = PrmInput::open(&prm, &f.model, 0.2, None).unwrap();
    let drifted = objective
        .clone()
        .with_prm(Some(retained.identity().clone()));
    let mut base = rustymetal::nn::LlamaModel::load(&f.model, Device::Cpu).unwrap();
    for (dir, requested, suffix) in [
        (
            &first,
            &plain,
            "PRIME --resume requires --prm-adapter <dir>",
        ),
        (
            &prm,
            &objective,
            "--prm-adapter cannot be enabled when resuming a checkpoint saved without PRIME",
        ),
        (
            &first,
            &drifted,
            "reward model identity does not match the checkpoint",
        ),
    ] {
        let refused = RlTrainer::from_checkpoint(dir, &mut base, &expect, requested);
        assert!(matches!(refused, Err(Error::InvalidArgument(message)) if message == suffix));
        assert!(base.adapter.is_none());
    }
    let mut trainer = RlTrainer::from_checkpoint(&prm, &mut base, &expect, &plain)
        .unwrap()
        .trainer;
    let frozen = retained.load(&base, true).unwrap();
    assert!(
        matches!(trainer.set_prm(frozen), Err(Error::InvalidArgument(message))
        if message == "--prm-adapter cannot be enabled when resuming a checkpoint saved without PRIME")
    );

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

#[cfg(target_os = "macos")]
#[test]
fn prime_metal_resume_contract() {
    use rustymetal::lora::checkpoint::SaveReason;

    let f = Fixture::new("prime-metal-resume");
    let prm = f.root.join("prm");
    start(&f, &prm);
    fs::remove_file(&f.log).unwrap();
    fs::remove_file(&f.starts).unwrap();
    let cmd = f.command("good");
    let launch =
        |out: &Path, extra: &[&str]| run_code(&[f.args(out, &cmd).as_slice(), extra].concat());
    let run = [&RUN[..], &["--updates-per-cohort=2", "--prm-beta=0.25"]].concat();
    let flag = f.root.join("yield-flag");
    fs::write(&flag, []).unwrap();
    let yielded = f.root.join("yielded");
    let (code, _, err) = launch(
        &yielded,
        &[
            run.as_slice(),
            &[
                "--prm-adapter",
                prm.to_str().unwrap(),
                "--yield-on-file",
                flag.to_str().unwrap(),
                "--min-hold-secs=0",
            ],
        ]
        .concat(),
    );
    assert_eq!(code, Some(75), "first Metal cohort: {err}");
    let saved = peek_trainer_state_metadata(&yielded).unwrap();
    assert_eq!(saved.completed_steps, 2);
    assert_eq!(saved.next_example_idx, 1);
    assert_eq!(saved.save_reason, Some(SaveReason::CooperativeYield));
    let objective = saved.rl_objective.unwrap();
    assert_eq!(objective.config().updates_per_cohort, 2);
    assert_eq!(objective.config().rollout_temp.to_bits(), 0.75f32.to_bits());
    assert_eq!(objective.prm().unwrap().beta().to_bits(), 0.25f32.to_bits());
    assert_eq!(f.logs().len(), 1);
    assert_eq!(fs::read(&f.starts).unwrap(), b"1");

    let moved = f.root.join("relocated-prm");
    fs::rename(&prm, &moved).unwrap();
    let relocated = ["--prm-adapter", moved.to_str().unwrap()];
    let resume = [&["--resume", yielded.to_str().unwrap()][..], &relocated].concat();

    let rejected = f.root.join("rejected");
    let changed_beta = [resume.as_slice(), &["--prm-beta=0.5"]].concat();
    let state_files = [
        CONFIG_FILE,
        WEIGHTS_FILE,
        OPTIMIZER_STATE_FILE,
        TRAINER_STATE_FILE,
    ];
    let before = state_files.map(|name| fs::read(yielded.join(name)).unwrap());
    let request_log = fs::read(&f.log).unwrap();
    let suffix = "reward model identity does not match the checkpoint";
    fail(launch(&rejected, &changed_beta), suffix);

    // The mapping counter is thread-local, so probe the same CLI path in-process.
    let maps = rustymetal::weight_file_mappings_created();
    let args = [&f.args(&rejected, &cmd)[1..], changed_beta.as_slice()].concat();
    let error = crate::rl_train_bin::support::run(args.into_iter().map(str::to_owned).collect());
    assert!(matches!(error, Err(rustymetal::Error::InvalidArgument(msg)) if msg == suffix));
    assert_eq!(rustymetal::weight_file_mappings_created(), maps);
    assert_eq!(
        fs::read(&f.starts).unwrap(),
        b"1",
        "judge launched on refusal"
    );
    assert_eq!(fs::read(&f.log).unwrap(), request_log);
    assert!(!rejected.exists());
    for (name, bytes) in state_files.into_iter().zip(before) {
        assert!(
            fs::read(yielded.join(name)).unwrap() == bytes,
            "refusal modified {name}"
        );
    }

    let resumed = f.root.join("resumed");
    let (code, _, err) = launch(&resumed, &resume);
    assert_eq!(code, Some(0), "resumed Metal training: {err}");
    let final_state = peek_trainer_state_metadata(&resumed).unwrap();
    assert_eq!(final_state.completed_steps, 6);
    assert_eq!(final_state.rl_objective.as_ref(), Some(&objective));
    let split_requests = judge_request_payloads(&f, &[1, 1, 2]);
    assert_eq!(fs::read(&f.starts).unwrap(), b"11");
    fs::remove_file(&f.log).unwrap();
    fs::remove_file(&f.starts).unwrap();

    let full = f.root.join("full");
    let (code, _, err) = launch(&full, &[run.as_slice(), &relocated].concat());
    assert_eq!(code, Some(0), "uninterrupted Metal training: {err}");
    assert_eq!(fs::read(&f.starts).unwrap(), b"1");
    assert_eq!(split_requests, judge_request_payloads(&f, &[1, 2, 3]));
    for name in state_files {
        let expected = fs::read(full.join(name)).unwrap();
        assert!(
            fs::read(resumed.join(name)).unwrap() == expected,
            "resume changed {name}"
        );
    }
}

#[cfg(target_os = "macos")]
fn judge_request_payloads(f: &Fixture, transport_ids: &[u64]) -> Vec<Json> {
    let logs = f.logs();
    assert_eq!(logs.len(), transport_ids.len());
    // Request IDs count exchanges within a single training process.
    logs.iter()
        .zip(transport_ids)
        .map(|(row, id)| {
            let request = row.get("request").unwrap();
            assert_eq!(request.get("req_id").and_then(Json::as_u64), Some(*id));
            Json::Object(
                request
                    .as_object()
                    .unwrap()
                    .iter()
                    .filter(|(key, _)| key != "req_id")
                    .cloned()
                    .collect(),
            )
        })
        .collect()
}
