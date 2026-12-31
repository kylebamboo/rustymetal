mod flags;
pub(super) mod prime;
#[cfg(unix)]
mod reward_limits;

use crate::{MISSING, TmpPath, run_code, write_tiny_model};
use rustymetal::json::{self, Json};
use rustymetal::lora::checkpoint::{peek_trainer_state_metadata, read_latest_checkpoint};
use std::fs;
use std::path::{Path, PathBuf};

pub(super) fn rl_train_flags() {
    let bad = [
        (
            "--loss",
            "cispo",
            "unknown --loss \"cispo\" (expected gs-cispo)",
        ),
        (
            "--gspo-eps-low",
            "1",
            "--gspo-eps-low must be finite in [0, 1)",
        ),
        (
            "--gspo-eps-low",
            "nan",
            "--gspo-eps-low must be finite in [0, 1)",
        ),
        (
            "--gspo-eps-high",
            "-1",
            "--gspo-eps-high must be finite and >= 0",
        ),
        ("--kl-coef", "inf", "--kl-coef must be finite and >= 0"),
        (
            "--group-size",
            "1",
            "--group-size must be an integer in 2..=4294967295",
        ),
        (
            "--updates-per-cohort",
            "0",
            "--updates-per-cohort must be an integer in 1..=4294967295",
        ),
        (
            "--max-group-attempts",
            "0",
            "--max-group-attempts must be an integer in 1..=4294967295",
        ),
        (
            "--rollout-max-tokens",
            "4194304",
            "--group-size times --rollout-max-tokens must be below 16777216",
        ),
        (
            "--rollout-temp",
            "1e-39",
            "--rollout-temp must be a positive normal finite F32",
        ),
        (
            "--rollout-seed",
            "-1",
            "--rollout-seed must be an unsigned 64-bit integer",
        ),
        (
            "--overlong-buffer",
            "33",
            "--overlong-buffer must be in 0..=--rollout-max-tokens",
        ),
        (
            "--overlong-penalty",
            "1",
            "--overlong-penalty requires --overlong-buffer > 0",
        ),
        (
            "--component-weight",
            "a=0",
            "invalid --component-weight: expected unique KEY=WEIGHT entries, with at least one positive finite weight",
        ),
    ];
    for (flag, value, expected) in bad {
        refusal(&[flag, value], expected);
        refusal(&[&format!("{flag}={value}")], expected);
    }
    for (args, suffix) in [
        (
            &["--cispo-eps-high", "1"][..],
            "--cispo-eps-high is not valid with --loss gs-cispo",
        ),
        (
            &["--reward-url", "http://example.invalid"][..],
            "unknown flag --reward-url",
        ),
        (
            &["--allow-remote-reward-url"][..],
            "unknown flag --allow-remote-reward-url",
        ),
        (
            &["--exact-rollouts=yes"][..],
            "--exact-rollouts does not take a value",
        ),
        (
            &["--steps", "4", "--steps=6"][..],
            "--steps may be specified only once",
        ),
        (
            &["--resume=a", "--init-adapter=b"][..],
            "--resume and --init-adapter are mutually exclusive",
        ),
        (
            &["--init-adapter=a", "--kl-coef=0.1"][..],
            "--init-adapter with --kl-coef > 0 requires --allow-base-ref",
        ),
        (
            &["--allow-base-ref"][..],
            "--allow-base-ref requires --init-adapter and --kl-coef > 0",
        ),
        (
            &["--reward-arg=literal"][..],
            "--reward-arg requires --reward-cmd",
        ),
        (
            &["--reward-timeout-ms=100"][..],
            "--reward-timeout-ms requires --reward-cmd",
        ),
        (
            &["--reward-cmd=test", "--preflight-only", "--out="][..],
            "--out requires a nonempty path",
        ),
        (
            &["--reward-cmd=test", "--preflight-only", "--yield-on-file="][..],
            "--yield-on-file requires a nonempty path",
        ),
        (&["--data", "--cpu"][..], "--data requires a value"),
        (&["--data", "--out=out"][..], "--data requires a value"),
        (
            &["--reward-cmd=test", "--min-lr=0.00001"][..],
            "nonzero --min-lr requires --lr-schedule linear or cosine",
        ),
        (
            &[
                "--reward-cmd=test",
                "--lr-schedule=constant",
                "--min-lr",
                "0.00001",
            ][..],
            "nonzero --min-lr requires --lr-schedule linear or cosine",
        ),
        (&[][..], "--reward-cmd is required"),
        (
            &["--reward-cmd=test", "--reward-timeout-ms=99"][..],
            "--reward-timeout-ms must be in [100, 600000]",
        ),
        (
            &["--reward-cmd=test", "--keep-last-checkpoints=1"][..],
            "--keep-last-checkpoints requires --save-every",
        ),
        (
            &["--reward-cmd=test", "--steps=3"][..],
            "GS-CISPO requires whole rollout-cohort checkpoints",
        ),
        (
            &["--reward-cmd=test", "--save-every=3"][..],
            "GS-CISPO requires whole rollout-cohort checkpoints",
        ),
        (
            &["--reward-cmd=test", "--max-steps-this-run=3"][..],
            "GS-CISPO requires whole rollout-cohort checkpoints",
        ),
        (
            &["--reward-cmd=test", "--telemetry-jsonl="][..],
            "--telemetry-jsonl requires a nonempty path",
        ),
        (
            &[
                "--reward-cmd=test",
                "--preflight-only",
                "--telemetry-jsonl=x",
            ][..],
            "--telemetry-jsonl cannot be combined with --preflight-only",
        ),
        (
            &[
                "--reward-cmd=test",
                "--data=x",
                "--out=out",
                "--telemetry-jsonl=x",
            ][..],
            "--telemetry-jsonl path overlaps a training input or output",
        ),
    ] {
        refusal(args, suffix);
    }
    for alias in ["rl-train", "rl_train", "rl"] {
        let (code, help, stderr) = run_code(&[alias, "--help"]);
        assert_eq!(code, Some(0), "{stderr}");
        assert!(help.contains("--updates-per-cohort") && help.contains("--reward-cmd"));
        let (code, _, stderr) = run_code(&[alias, "--reward-url=ignored"]);
        assert_eq!(code, Some(2));
        assert_eq!(stderr, "rl-train: unknown flag --reward-url\n");
    }
    flags::check_header_and_path_flags();
    #[cfg(unix)]
    {
        flags::check_reward_timeout_bounds();
        flags::check_concrete_input_paths();
    }
}

fn missing_projection(original: &[u8]) -> Vec<u8> {
    let mut bytes = original.to_vec();
    let name = b"model.layers.0.self_attn.q_proj.weight";
    let offset = original
        .windows(name.len())
        .position(|key| key == name)
        .unwrap();
    bytes[offset] = b'x';
    bytes
}

fn refusal(args: &[&str], suffix: &str) {
    let mut invocation = vec!["rl-train", MISSING];
    invocation.extend_from_slice(args);
    let (code, _, stderr) = run_code(&invocation);
    assert_eq!(code, Some(2), "{args:?}: {stderr}");
    assert_eq!(stderr, format!("rl-train: {suffix}\n"), "{args:?}");
}

struct Fixture {
    root: TmpPath,
    model: PathBuf,
    data: PathBuf,
    script: PathBuf,
    log: PathBuf,
    #[cfg(unix)]
    starts: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let root = TmpPath::dir(label, "work");
        let model = root.join("model");
        write_tiny_model(&model);
        let config = model.join("config.json");
        let mut fields = json::parse(&fs::read_to_string(&config).unwrap())
            .unwrap()
            .as_object()
            .unwrap()
            .to_vec();
        fields.push(("max_position_embeddings".into(), Json::from_u64(96)));
        fs::write(config, Json::Object(fields).to_json()).unwrap();
        let data = root.join("data.jsonl");
        fs::write(&data, "{\"prompt\":\"abc\"}\n{\"prompt\":\"xyz\"}\n").unwrap();
        let script = root.join("judge with spaces.py");
        fs::write(
            &script,
            r#"
import json
from pathlib import Path
import sys
import time

mode, log = sys.argv[1:3]
with Path(log).with_suffix('.starts').open('ab') as startup:
    startup.write(b'1')
for line in sys.stdin:
    req = json.loads(line)
    with open(log, 'a', encoding='utf-8') as file:
        file.write(json.dumps({'request': req, 'args': sys.argv[3:]}) + '\n')
    req_id = req['req_id']
    if mode == 'retry' and req_id == 1:
        sys.stderr.write('judge restart\n')
        sys.exit(1)
    if mode == 'retry' and req_id == 2:
        req_id += 91
    if mode == 'timeout':
        time.sleep(8)
    if mode == 'oversize':
        print('x' * (4 * 1024 * 1024 + 1), flush=True)
        continue
    if mode == 'invalid':
        print('{"req_id":1,"results":[]}', flush=True)
        continue
    results = []
    for member in reversed(req['group']):
        idx = member['idx']
        result = {'idx': idx}
        if mode == 'components':
            # Admission requires variation from the 128-byte key.
            result['components'] = {f'component-{i}': 1 for i in range(63)}
            result['components']['λ' * 64] = idx
        else:
            result['scalar'] = 0 if mode == 'equal' else idx
        if idx == 0 and mode.startswith('spans-'):
            span_count = int(mode.split('-', 1)[1])
            result['token_spans'] = [{'start': 0, 'end': 1, 'delta': 0}] * span_count
        results.append(result)
    response = json.dumps({'req_id': req_id, 'results': results})
    assert len(response.encode('utf-8')) < 4 * 1024 * 1024
    print(response, flush=True)
"#,
        )
        .unwrap();
        let log = root.join("requests.jsonl");
        Self {
            root,
            model,
            data,
            script,
            #[cfg(unix)]
            starts: log.with_extension("starts"),
            log,
        }
    }

    fn command(&self, mode: &str) -> String {
        format!(
            "python3 '{}' {mode} '{}'",
            self.script.display(),
            self.log.display()
        )
    }

    fn logs(&self) -> Vec<Json> {
        fs::read_to_string(&self.log)
            .unwrap()
            .lines()
            .map(|line| json::parse(line).unwrap())
            .collect()
    }

    fn args<'a>(&'a self, out: &'a Path, command: &'a str) -> [&'a str; 9] {
        [
            "rl-train",
            self.model.to_str().unwrap(),
            "--data",
            self.data.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--reward-cmd",
            command,
            "--skip-preflight",
        ]
    }

    fn run(&self, out: &Path, command: &str, extra: &[&str]) -> (Option<i32>, String, String) {
        run_code(&[self.args(out, command).as_slice(), &["--cpu"], extra].concat())
    }
}

#[cfg(unix)]
pub(super) fn rl_train_reward_protocol() {
    reward_limits::check_span_count();
    reward_limits::check_component_weights();

    let f = Fixture::new("rl-protocol");
    for command in [
        "''", "a 'b", "a \\", "a; b", "a | b", "a & b", "a `b", "a $(b)", "a > b", "a < b",
    ] {
        let (code, _, err) = f.run(&f.root.join("invalid"), command, &["--raw"]);
        assert_eq!(code, Some(2), "{command}: {err}");
        assert!(err.starts_with("rl-train: invalid --reward-cmd: "), "{err}");
    }
    let (code, _, err) = f.run(
        &f.root.join("no-spawn"),
        &f.command("good"),
        &["--raw", "--preflight-only"],
    );
    assert_eq!(code, Some(0), "{err}");
    assert!(!f.log.exists());
    assert!(!f.root.join("no-spawn").exists());

    let telemetry = f.root.join("telemetry.jsonl");
    let out = f.root.join("trained");
    let (code, _, err) = f.run(
        &out,
        &f.command("retry"),
        &[
            "--raw",
            "--steps=2",
            "--group-size=2",
            "--rollout-max-tokens=1",
            "--rollout-temp=0.75",
            "--reward-arg",
            "literal ;|&$",
            "--reward-arg=",
            "--telemetry-jsonl",
            telemetry.to_str().unwrap(),
        ],
    );
    assert_eq!(code, Some(0), "{err}");
    assert!(
        err.contains("reward attempt 1/3 failed") && err.contains("reward attempt 2/3 failed"),
        "{err}"
    );
    let records = f.logs();
    assert_eq!(records.len(), 3);
    let group = records[0].get("request").unwrap().get("group");
    for (i, row) in records.iter().enumerate() {
        let request = row.get("request").unwrap();
        assert_eq!(
            request.get("req_id").and_then(Json::as_u64),
            Some(i as u64 + 1)
        );
        assert_eq!(request.get("group"), group);
        assert_eq!(
            row.get("args").unwrap().as_array().unwrap(),
            [
                Json::String("literal ;|&$".into()),
                Json::String(String::new()),
            ]
        );
    }
    let telemetry = fs::read_to_string(telemetry).unwrap();
    let row = json::parse(&telemetry).unwrap();
    assert_eq!(row.get("N").and_then(Json::as_u64), Some(2));
    assert_eq!(
        row.get("kl_t1_t2_est")
            .and_then(Json::as_f64)
            .map(f64::to_bits),
        Some(0)
    );
    assert_eq!(
        row.get("p99_abs_logp_drift")
            .and_then(Json::as_f64)
            .map(f64::to_bits),
        Some(0)
    );

    for (mode, expected) in [
        ("invalid", "invalid GS-CISPO reward payload"),
        ("oversize", "invalid GS-CISPO reward payload"),
        ("equal", "insufficient nonconstant rollout groups"),
        ("timeout", "reward daemon failed after 3 attempts"),
    ] {
        let out = f.root.join(mode);
        let (code, _, err) = f.run(
            &out,
            &f.command(mode),
            &[
                "--raw",
                "--steps=2",
                "--group-size=2",
                "--rollout-max-tokens=1",
                "--max-group-attempts=1",
                "--reward-timeout-ms=150",
                "--save-trainer-state",
            ],
        );
        assert_eq!(code, Some(2), "{mode}: {err}");
        assert!(err.contains(expected), "{mode}: {err}");
        assert!(!out.exists());
    }
    let unavailable = f.root.join("denied");
    fs::write(&unavailable, "invalid executable").unwrap();
    for (program, expected) in [
        ("/does-not-exist/reward", "No such file"),
        (unavailable.to_str().unwrap(), "Permission denied"),
    ] {
        let (code, _, err) = f.run(
            &f.root.join("missing"),
            program,
            &[
                "--raw",
                "--steps=2",
                "--group-size=2",
                "--rollout-max-tokens=1",
            ],
        );
        assert_eq!(code, Some(2), "{err}");
        assert!(
            err.contains(expected) && !err.contains("attempt 1/3"),
            "{err}"
        );
    }
    check_loop_guard_cli();
}

#[cfg(unix)]
fn check_loop_guard_cli() {
    use rustymetal::serve::loop_guard::SHORT_CYCLE_MIN_SPAN;
    use rustymetal::{Array, Device, Dtype, safetensors};
    let f = Fixture::new("rl-loop-guard");
    let config = f.model.join("config.json");
    let mut fields = json::parse(&fs::read_to_string(&config).unwrap())
        .unwrap()
        .as_object()
        .unwrap()
        .to_vec();
    fields.push(("eos_token_id".into(), Json::from_u64(63)));
    fields.push(("pad_token_id".into(), Json::from_u64(0)));
    fs::write(config, Json::Object(fields).to_json()).unwrap();
    let tokenizer = f.model.join("tokenizer.json");
    let content = fs::read_to_string(&tokenizer).unwrap()
        .replace(r#""8":62"#, r#""<think>":62"#)
        .replace(r#""9":63"#, r#""<eos>":63"#)
        .replace(r#""added_tokens":[]"#, r#""added_tokens":[{"id":62,"content":"<think>","special":true},{"id":63,"content":"<eos>","special":true}]"#);
    fs::write(tokenizer, content).unwrap();
    fs::write(&f.data, "{\"prompt\":\"a\"}\n{\"prompt\":\"c\"}\n").unwrap();

    let weights = f.model.join("model.safetensors");
    let source = safetensors::SafeTensors::open(&weights, Device::Cpu).unwrap();
    let tensors = source
        .tensors()
        .iter()
        .map(|info| {
            let n = info.shape.iter().product();
            let mut values = vec![0.0; n];
            if info.name.ends_with("norm.weight") {
                values.fill(1.0);
            } else if info.name == "model.embed_tokens.weight" {
                for (id, axis) in [(2, 0), (62, 1), (0, 1), (4, 2)] {
                    values[id * 32 + axis] = 1.0;
                }
            } else if info.name == "lm_head.weight" {
                for (id, axis) in [(62, 0), (0, 1), (63, 2)] {
                    values[id * 32 + axis] = 32.0;
                }
            }
            let array = Array::from_slice(&values, &info.shape, Device::Cpu)
                .unwrap()
                .astype(Dtype::BF16);
            (info.name.as_str(), array)
        })
        .collect::<Vec<_>>();
    let refs = tensors
        .iter()
        .map(|(name, array)| (*name, array))
        .collect::<Vec<_>>();
    safetensors::save(&weights, &refs, &[]).unwrap();

    let (code, _, err) = f.run(
        &f.root.join("guard"),
        &f.command("good"),
        &[
            "--raw",
            "--steps=2",
            "--updates-per-cohort=1",
            "--group-size=2",
            "--rollout-max-tokens=32",
            "--overlong-buffer=32",
        ],
    );
    assert_eq!(code, Some(0), "{err}");
    let logs = f.logs();
    assert_eq!(logs.len(), 2);
    for (record, finish) in logs.iter().zip(["loop_guard", "stop"]) {
        let items = record
            .get("request")
            .unwrap()
            .get("group")
            .unwrap()
            .as_array()
            .unwrap();
        for item in items {
            assert_eq!(item.get("finish").and_then(Json::as_str), Some(finish));
            let ids = item.get("token_ids").unwrap().as_array().unwrap();
            let ids = ids
                .iter()
                .map(|item| item.as_u64().unwrap())
                .collect::<Vec<_>>();
            let thoughts = item.get("thought_tokens").and_then(Json::as_u64);
            if finish == "loop_guard" {
                assert_eq!(ids[0], 62);
                assert_eq!(&ids[1..], vec![0; SHORT_CYCLE_MIN_SPAN]);
                assert_eq!(thoughts, Some(SHORT_CYCLE_MIN_SPAN as u64));
            } else {
                assert_eq!(ids, [63]);
                assert_eq!(thoughts, Some(0));
            }
        }
    }
}

#[cfg(unix)]
pub(super) fn rl_train_resume() {
    let f = Fixture::new("rl-resume");
    let first = f.root.join("first");
    let command = f.command("good");
    let (code, _, err) = f.run(
        &first,
        &command,
        &[
            "--raw",
            "--steps=8",
            "--group-size=2",
            "--rollout-max-tokens=1",
            "--rollout-temp=0.75",
            "--rollout-seed=18446744073709551615",
            "--save-every=2",
            "--max-steps-this-run=2",
        ],
    );
    assert_eq!(code, Some(0), "{err}");
    let meta = peek_trainer_state_metadata(&first).unwrap();
    assert_eq!(meta.completed_steps, 2);
    assert_eq!(meta.next_example_idx, 1);
    let next = f.root.join("next");
    let resume = first.to_str().unwrap();
    let logs = f.logs().len();
    for (override_flag, suffix) in [
        (
            "--gspo-eps-high=0.5",
            "RL objective does not match the saved training state",
        ),
        (
            "--steps=5",
            "GS-CISPO requires whole rollout-cohort checkpoints",
        ),
        (
            "--save-every=1",
            "GS-CISPO requires whole rollout-cohort checkpoints",
        ),
        (
            "--max-steps-this-run=1",
            "GS-CISPO requires whole rollout-cohort checkpoints",
        ),
    ] {
        let (code, _, err) = f.run(&next, &command, &["--resume", resume, override_flag]);
        assert_eq!(code, Some(2));
        assert_eq!(err, format!("rl-train: {suffix}\n"));
    }
    fs::write(
        &f.data,
        "{\"prompt\":\"abc\",\"prompt_id\":\"changed\"}\n{\"prompt\":\"xyz\"}\n",
    )
    .unwrap();
    let weights = f.model.join("model.safetensors");
    let original = fs::read(&weights).unwrap();
    fs::write(&weights, missing_projection(&original)).unwrap();
    let (code, _, err) = f.run(&next, &command, &["--resume", resume]);
    assert_eq!(code, Some(2));
    assert_eq!(err, "rl-train: dataset_sha256 mismatch\n");
    assert_eq!(f.logs().len(), logs);
    assert!(!next.exists());
    fs::write(
        &f.data,
        "{\"prompt\":\"abc\",\"prompt_id\":\"row_1\"}\n{\"prompt\":\"xyz\"}\n",
    )
    .unwrap();

    // Same encoded prompts with a missing projection prove these refusals come before mapping.
    let expect_base = rustymetal::dpo::rl::rl_model_and_tokenizer_sha256(&f.model)
        .unwrap()
        .0;
    let (code, _, err) = f.run(&next, &command, &["--resume", resume]);
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        format!(
            "rl-train: lora resume: base model mismatch ({}!={}); use --init-adapter\n",
            &meta.base_model_sha256[..16],
            &expect_base[..16]
        )
    );

    let tokenizer = f.model.join("tokenizer.json");
    let original_tokenizer = fs::read_to_string(&tokenizer).unwrap();
    fs::write(&tokenizer, format!("{original_tokenizer}\n")).unwrap();
    let expect_tokenizer = rustymetal::dpo::rl::rl_model_and_tokenizer_sha256(&f.model)
        .unwrap()
        .1;
    let (code, _, err) = f.run(&next, &command, &["--resume", resume]);
    assert_eq!(code, Some(2), "{err}");
    assert_eq!(
        err,
        format!(
            "rl-train: lora resume: tokenizer_sha256 mismatch (ckpt {}, cur {})\n",
            &meta.tokenizer_sha256[..16],
            &expect_tokenizer[..16]
        )
    );
    let (code, _, err) = f.run(&next, &command, &["--resume", resume, "--preflight-only"]);
    assert_eq!(code, Some(0), "{err}");
    assert_eq!(f.logs().len(), logs);
    assert!(!next.exists());
    fs::write(&tokenizer, original_tokenizer).unwrap();
    fs::write(&weights, original).unwrap();

    flags::check_resume_aliases(&f, &first, &command);

    let (code, _, err) = f.run(&next, &f.command("equal"), &["--resume", resume]);
    assert_eq!(code, Some(2));
    assert_eq!(
        err,
        "rl-train: RL objective does not match the saved training state\n"
    );
    assert_eq!(f.logs().len(), logs);

    let yielded = f.root.join("yielded");
    let flag = f.root.join("yield");
    fs::write(&flag, []).unwrap();
    let (code, _, err) = f.run(
        &yielded,
        &command,
        &[
            "--resume",
            resume,
            "--yield-on-file",
            flag.to_str().unwrap(),
            "--min-hold-secs=0",
        ],
    );
    assert_eq!(code, Some(75), "{err}");
    let yielded = peek_trainer_state_metadata(&yielded).unwrap();
    assert_eq!(yielded.completed_steps, 4);
    assert_eq!(
        yielded.save_reason,
        Some(rustymetal::lora::checkpoint::SaveReason::CooperativeYield)
    );

    let equivalent = format!(
        r#""python3" "{}" "good" "{}""#,
        f.script.display(),
        f.log.display()
    );
    let (code, _, err) = f.run(
        &next,
        &equivalent,
        &[
            "--resume",
            resume,
            "--reward-timeout-ms=500",
            "--save-every=2",
            "--keep-last-checkpoints=1",
        ],
    );
    assert_eq!(code, Some(0), "{err}");
    let finished = peek_trainer_state_metadata(&next).unwrap();
    assert_eq!(finished.completed_steps, 8);
    assert_eq!(finished.next_example_idx, 4);
    assert_eq!(finished.epoch, 2);
    assert_eq!(finished.rl_objective, meta.rl_objective);
    assert_eq!(read_latest_checkpoint(&next).unwrap().path, ".");
    let snapshot = next.join("checkpoints/step-000006");
    assert!(snapshot.is_dir());
    assert!(!next.join("checkpoints/step-000004").exists());
    let (code, _, err) = f.run(
        &next,
        &command,
        &[
            "--resume",
            snapshot.to_str().unwrap(),
            "--save-every=2",
            "--preflight-only",
        ],
    );
    assert_eq!(code, Some(0), "{err}");
    let (code, _, err) = f.run(
        &first,
        &command,
        &["--resume", resume, "--max-steps-this-run=2"],
    );
    assert_eq!(code, Some(0), "{err}");
    let in_place = peek_trainer_state_metadata(&first).unwrap();
    assert_eq!(in_place.completed_steps, 4);

    for trainer in ["lora-train", "dpo-train"] {
        let (code, _, err) = run_code(&[
            trainer,
            MISSING,
            "--resume",
            resume,
            "--out",
            next.to_str().unwrap(),
        ]);
        assert!(code.is_some_and(|code| code != 0));
        assert!(
            err.contains("RL objective does not match the saved training state"),
            "{err}"
        );
    }
}
