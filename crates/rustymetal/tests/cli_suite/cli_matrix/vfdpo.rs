#[test]
fn vfdpo_flags() {
    vfdpo::flags();
}

#[test]
fn vfdpo_resume_telemetry() {
    vfdpo::resume_telemetry();
}

mod vfdpo {
    mod cache_admission;
    #[cfg(target_os = "macos")]
    mod fast_resume;

    use crate::{MISSING, TmpPath, run_code, write_tiny_model};
    use rustymetal::json::{self, Json};
    use rustymetal::lora::checkpoint::{
        PreferenceObjective, RolloutSchedule, peek_trainer_state_metadata,
    };
    use std::fs;
    use std::path::Path;

    const MISMATCH: &str = "preference objective does not match the saved training state";
    const UNSUPPORTED: &str = "unsupported vfDPO rollout configuration";

    fn refuses(args: &[&str], expected: &str) {
        let (code, stdout, stderr) = run_code(args);
        assert_eq!(
            (code, stdout.as_str(), stderr.as_str()),
            (Some(2), "", format!("dpo-train: {expected}\n").as_str()),
            "{args:?}"
        );
    }

    fn success(args: &[&str]) -> String {
        let (code, _, stderr) = run_code(args);
        assert_eq!(code, Some(0), "{args:?}: {stderr}");
        stderr
    }

    fn with_config(path: &Path, fields: &str) {
        let config = path.join("config.json");
        let raw = fs::read_to_string(&config).unwrap();
        fs::write(config, format!("{{{fields},{}", &raw[1..])).unwrap();
    }

    pub(super) fn flags() {
        for alias in ["dpo-train", "dpo_train", "dpo"] {
            for (flag, bad, expected) in [
                (
                    "--loss",
                    "x",
                    "unknown preference --loss \"x\" (expected dpo, simpo, orpo, apo-down, token-weighted, cdpo, or vfdpo)",
                ),
                (
                    "--beta",
                    "1e-45",
                    "--beta must be finite and > 0 after F32 conversion and denormal flushing",
                ),
                (
                    "--label-smoothing",
                    "0.5",
                    "--label-smoothing must be finite in [0, 0.5) after F32 conversion",
                ),
                (
                    "--vfdpo-alpha",
                    "NaN",
                    "--vfdpo-alpha must be finite and > 0 after F32 conversion and denormal flushing",
                ),
                (
                    "--rollouts-per-step",
                    "3",
                    "--rollouts-per-step must be 1 or 2",
                ),
                (
                    "--rollout-max-tokens",
                    "4294967296",
                    "--rollout-max-tokens must be an integer in 1..=4294967295",
                ),
                (
                    "--rollout-temp",
                    "1e-45",
                    "--rollout-temp must be a positive normal finite F32",
                ),
                (
                    "--rollout-seed",
                    "18446744073709551616",
                    "--rollout-seed must be an unsigned 64-bit integer",
                ),
            ] {
                refuses(
                    &[
                        alias,
                        "--loss=vfdpo",
                        flag,
                        bad,
                        "--cpu",
                        "--out",
                        "unused",
                        MISSING,
                    ],
                    expected,
                );
                refuses(
                    &[
                        alias,
                        "--loss=vfdpo",
                        &format!("{flag}={bad}"),
                        "--cpu",
                        "--out",
                        "unused",
                        MISSING,
                    ],
                    expected,
                );
                if flag != "--loss" {
                    refuses(
                        &[
                            alias,
                            "--loss=vfdpo",
                            flag,
                            "--cpu",
                            "--out",
                            "unused",
                            MISSING,
                        ],
                        expected,
                    );
                }
            }
        }
        let run = |flags: &[&str], message: &str| {
            refuses(
                &[
                    &["dpo-train"][..],
                    flags,
                    &["--cpu", "--out", "unused", MISSING],
                ]
                .concat(),
                message,
            );
        };
        for temp in ["0", "-0.0", "-1", "inf", "NaN"] {
            run(
                &["--loss=vfdpo", &format!("--rollout-temp={temp}")],
                "--rollout-temp must be a positive normal finite F32",
            );
        }
        run(
            &["--loss=vfdpo", "--exact-rollouts=1"],
            "--exact-rollouts does not take a value",
        );
        run(
            &["--loss=vfdpo", "--exact-rollouts", "1"],
            "--exact-rollouts does not take a value",
        );
        for (flag, val) in [
            ("--vfdpo-alpha", "=0.04"),
            ("--rollouts-per-step", "=2"),
            ("--rollout-max-tokens", "=8"),
            ("--rollout-temp", "=0.75"),
            ("--rollout-seed", "=0"),
            ("--exact-rollouts", ""),
        ] {
            run(
                &["--loss=cdpo", &format!("{flag}{val}")],
                &format!("{flag} requires --loss vfdpo"),
            );
        }
        for loss in ["cdpo", "vfdpo"] {
            for flag in ["--gamma", "--lambda"] {
                run(
                    &[&format!("--loss={loss}"), &format!("{flag}=0")],
                    &format!("{flag} is not valid with --loss {loss}"),
                );
            }
        }
        for flag in ["--fast-train", "--autotune", "--recalibrate"] {
            run(
                &["--loss=vfdpo", flag],
                &format!("{flag} is not supported with --loss vfdpo"),
            );
            run(
                &[flag, "--loss=vfdpo"],
                &format!("{flag} is not supported with --loss vfdpo"),
            );
        }
        for (flags, error) in [
            (
                &["--ref-from-init-adapter"][..],
                "VfDPO requires a detached base reference",
            ),
            (
                &["--no-ref-cache"][..],
                "--no-ref-cache is not supported with --loss vfdpo",
            ),
            (
                &["--init-adapter=unused"][..],
                "--init-adapter with --loss vfdpo requires --allow-base-ref",
            ),
            (
                &["--allow-base-ref"][..],
                "--allow-base-ref requires --init-adapter <dir>",
            ),
            (
                &["--rewrite-ref-logprobs"][..],
                "--rewrite-ref-logprobs requires --cache-ref-logprobs <file>",
            ),
            (
                &["--steps=0"][..],
                "--loss vfdpo requires --steps in 1..=4294967295",
            ),
            (
                &["--steps=4294967296"][..],
                "--loss vfdpo requires --steps in 1..=4294967295",
            ),
            (
                &["--mem-budget=512M"][..],
                "--mem-budget requires --autotune or --recalibrate",
            ),
            (&["--offload=layer"][..], UNSUPPORTED),
            (&["--offload-embed"][..], UNSUPPORTED),
            (&["--dora"][..], UNSUPPORTED),
            (&["--dora-skip-normed"][..], UNSUPPORTED),
            (&["--ia3"][..], UNSUPPORTED),
            (&["--feedforward-modules=down_proj"][..], UNSUPPORTED),
            (&["--train-norms"][..], UNSUPPORTED),
            (&["--train-lm-head"][..], UNSUPPORTED),
            (&["--modules-to-save=norm"][..], UNSUPPORTED),
            (&["--peft-experts"][..], UNSUPPORTED),
            (&["--targets=attn+experts"][..], UNSUPPORTED),
            (&["--targets=routed-experts"][..], UNSUPPORTED),
        ] {
            run(&[&["--loss=vfdpo"][..], flags].concat(), error);
        }
        for (flags, error) in [
            (
                &["--ref-from-init-adapter"][..],
                "--ref-from-init-adapter requires --init-adapter <dir>",
            ),
            (
                &["--init-adapter=unused"][..],
                "--init-adapter with --loss cdpo requires --ref-from-init-adapter (recommended for SFT->DPO) or explicit --allow-base-ref",
            ),
            (
                &["--no-ref-cache", "--cache-ref-logprobs=unused"][..],
                "--no-ref-cache cannot be combined with --cache-ref-logprobs",
            ),
            (
                &["--allow-base-ref", "--ref-from-init-adapter"][..],
                "--allow-base-ref and --ref-from-init-adapter are mutually exclusive",
            ),
            (
                &[
                    "--ref-from-init-adapter",
                    "--no-ref-cache",
                    "--init-adapter=unused",
                ][..],
                "--ref-from-init-adapter cannot be combined with --no-ref-cache",
            ),
        ] {
            run(&[&["--loss=cdpo"][..], flags].concat(), error);
        }

        let work = TmpPath::dir("cli_vfdpo_flags", "root");
        let model = work.join("model");
        let out = work.join("out");
        let data = work.join("pairs.jsonl");
        fs::write(
            &data,
            "{\"prompt\":\"a\",\"chosen\":\"bc\",\"rejected\":\"cdef\"}\n",
        )
        .unwrap();
        write_tiny_model(&model);
        let m = model.to_str().unwrap();
        let out = out.to_str().unwrap();
        let data = data.to_str().unwrap();
        let detached = [
            "dpo-train",
            "--loss=vfdpo",
            "--cpu",
            "--raw",
            "--data",
            data,
            "--out",
            out,
            "--preflight-only",
        ];
        refuses(&[&detached[..], &[m]].concat(), UNSUPPORTED);
        let raw = fs::read_to_string(model.join("config.json")).unwrap();
        with_config(&model, "\"max_position_embeddings\":4");
        refuses(
            &[&detached[..], &["--rollout-max-tokens=4", m]].concat(),
            "--rollout-max-tokens exceeds model context with prompt at pair 1",
        );
        let report = success(&[&detached[..], &["--rollout-max-tokens=2", m]].concat());
        assert!(
            report.contains("offline bytes")
                && report.contains("online bytes (exact-cacheless-prefix-v1)"),
            "{report}"
        );
        assert!(!Path::new(out).exists());
        #[cfg(target_os = "macos")]
        {
            let fast = detached
                .into_iter()
                .filter(|f| *f != "--cpu")
                .chain(["--rollout-max-tokens=2", m])
                .collect::<Vec<_>>();
            let report = success(&fast);
            assert!(
                report.contains("online bytes (fast-native-kv-v1)"),
                "{report}"
            );
            assert!(!Path::new(out).exists());
        }
        fs::write(model.join("config.json"), &raw).unwrap();
        with_config(
            &model,
            "\"max_position_embeddings\":16,\"rope_scaling\":{\"type\":\"dynamic\",\"factor\":2.0}",
        );
        refuses(&[&detached[..], &[m]].concat(), UNSUPPORTED);
        fs::write(
            model.join("config.json"),
            raw.replace("\"qwen3\"", "\"gemma4\""),
        )
        .unwrap();
        refuses(&[&detached[..], &[m]].concat(), UNSUPPORTED);

        let adapter = work.join("adapter");
        fs::create_dir_all(&adapter).unwrap();
        for config in [
            r#"{"peft_type":"LORA","use_dora":true}"#,
            r#"{"peft_type":"IA3"}"#,
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"modules_to_save":["lm_head"]}"#,
            r#"{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":["mlp.experts"]}"#,
        ] {
            fs::write(adapter.join("adapter_config.json"), config).unwrap();
            refuses(
                &[
                    &detached[..],
                    &[
                        "--init-adapter",
                        adapter.to_str().unwrap(),
                        "--allow-base-ref",
                        m,
                    ],
                ]
                .concat(),
                UNSUPPORTED,
            );
        }
        let gguf = work.join("header-only.gguf");
        use rustymetal::gguf::Value;
        super::train_p2::write_streamed_gguf(
            &gguf,
            false,
            &[
                ("qwen3.block_count".into(), Value::U32(1)),
                ("qwen3.embedding_length".into(), Value::U32(32)),
                ("qwen3.attention.head_count".into(), Value::U32(2)),
                ("qwen3.feed_forward_length".into(), Value::U32(64)),
                ("qwen3.context_length".into(), Value::U32(16)),
                (
                    "qwen3.attention.layer_norm_rms_epsilon".into(),
                    Value::F32(1e-6),
                ),
            ],
        );
        let report = success(
            &[
                &detached[..],
                &["--rollout-max-tokens=2", gguf.to_str().unwrap()],
            ]
            .concat(),
        );
        assert!(report.contains("online bytes (exact-cacheless-prefix-v1)"));
        assert!(!Path::new(out).exists());

        cache_admission::check_writable_paths(&work, &detached, &gguf, Path::new(data), Path::new(out));
        let telemetry = work.join("ref.safetensors");
        refuses(
            &[
                "dpo-train",
                "--loss=vfdpo",
                "--cpu",
                "--out",
                out,
                "--cache-ref-logprobs",
                telemetry.to_str().unwrap(),
                "--telemetry-jsonl",
                telemetry.to_str().unwrap(),
                MISSING,
            ],
            "--telemetry-jsonl path overlaps a training input or output",
        );
    }

    fn read_jsonl(path: &Path) -> Vec<Json> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| json::parse(line).unwrap())
            .collect()
    }

    fn refuse_nonfinite_without_step(model: &Path, data: &str, work: &Path) {
        use rustymetal::{
            Array, BinaryOp, Device,
            safetensors::{SafeTensors, save},
        };

        let weights = model.join("model.safetensors");
        let st = SafeTensors::open(&weights, Device::Cpu).unwrap();
        let scale = Array::scalar(64.0, Device::Cpu).unwrap();
        let expanded = st
            .names()
            .map(|name| {
                let mut weight = st.get(name).unwrap();
                if name == "lm_head.weight" {
                    let t = weight.dtype();
                    weight = weight
                        .try_binary(&scale.try_astype(t).unwrap(), BinaryOp::Mul)
                        .unwrap()
                        .try_astype(t)
                        .unwrap();
                }
                (name, weight)
            })
            .collect::<Vec<_>>();
        save(
            &weights,
            &expanded.iter().map(|(n, a)| (*n, a)).collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
        let output = work.join("aborted");
        let telemetry = work.join("aborted.jsonl");
        let (status, _, stderr) = run_code(&[
            "dpo-train",
            "--loss=vfdpo",
            "--cpu",
            "--raw",
            "--data",
            data,
            "--steps=2",
            "--rollout-max-tokens=1",
            "--rollout-temp=1.17549435e-38",
            "--save-every=1",
            "--out",
            output.to_str().unwrap(),
            "--telemetry-jsonl",
            telemetry.to_str().unwrap(),
            model.to_str().unwrap(),
        ]);
        assert_eq!(status, Some(2), "{stderr}");
        assert!(
            stderr.ends_with("dpo-train: non-finite or empty vfDPO rollout\n"),
            "{stderr}"
        );
        let records = read_jsonl(&telemetry);
        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0].get("event").and_then(Json::as_str),
            Some("run_start")
        );
        assert!(!output.join("trainer_state.json").exists());
        assert!(!output.join("checkpoints").exists());
    }

    pub(super) fn resume_telemetry() {
        let work = TmpPath::dir("cli_vfdpo_resume", "root");
        let base = work.join("model");
        let first = work.join("first");
        let second = work.join("second");
        let telemetry = work.join("train.jsonl");
        let data = work.join("pairs.jsonl");
        let sentinel = work.join("yield");
        write_tiny_model(&base);
        with_config(
            &base,
            "\"max_position_embeddings\":32,\"eos_token_id\":[7,7,2,999]",
        );
        fs::write(
            &data,
            "{\"prompt\":\"abc\",\"chosen\":\"de\",\"rejected\":\"fghij\"}\n",
        )
        .unwrap();
        fs::write(&sentinel, "yield").unwrap();
        let m = base.to_str().unwrap();
        let p = data.to_str().unwrap();
        let a = first.to_str().unwrap();
        let b = second.to_str().unwrap();
        let log = telemetry.to_str().unwrap();
        let args = [
            "dpo-train",
            "--cpu",
            "--raw",
            "--data",
            p,
            "--skip-preflight",
        ];
        let first_args = [
            &args[..],
            &[
                "--loss=vfdpo",
                "--beta=0.5",
                "--label-smoothing=-0",
                "--vfdpo-alpha=0.06",
                "--rollouts-per-step",
                "2",
                "--rollout-max-tokens=4",
                "--rollout-temp",
                "0.75",
                "--rollout-seed=42",
                "--steps=2",
                "--ema-decay=0.75",
                "--save-every=1",
                "--yield-on-file",
                sentinel.to_str().unwrap(),
                "--min-hold-secs=0",
                "--telemetry-jsonl",
                log,
                "--out",
                a,
                m,
            ],
        ]
        .concat();
        let (code, _, stderr) = run_code(&first_args);
        assert_eq!(code, Some(75), "{stderr}");
        let first_state = peek_trainer_state_metadata(&first).unwrap();
        let Some(PreferenceObjective::Vfdpo {
            beta_bits,
            label_smoothing_bits,
            ref rollout,
            ..
        }) = first_state.preference_objective
        else {
            panic!("expected bound VfDPO state");
        };
        assert_eq!(
            (
                beta_bits,
                label_smoothing_bits,
                rollout.alpha_bits,
                rollout.temp_bits
            ),
            (0.5_f32.to_bits(), 0, 0.06_f32.to_bits(), 0.75_f32.to_bits())
        );
        assert_eq!(
            (
                rollout.per_step,
                rollout.max_tokens,
                rollout.seed,
                rollout.schedule
            ),
            (2, 4, 42, RolloutSchedule::Exact)
        );
        assert_eq!(rollout.stop_ids, [2, 7]);
        assert_eq!(
            first_state.save_reason,
            Some(rustymetal::lora::checkpoint::SaveReason::CooperativeYield)
        );
        let continuous = work.join("continuous");
        let continuous_path = continuous.to_str().unwrap();
        let quiet = first_args
            .iter()
            .copied()
            .filter(|arg| {
                ![
                    "--yield-on-file",
                    sentinel.to_str().unwrap(),
                    "--min-hold-secs=0",
                    "--telemetry-jsonl",
                    log,
                ]
                .contains(arg)
            })
            .map(|arg| if arg == a { continuous_path } else { arg })
            .collect::<Vec<_>>();
        success(&quiet);
        let periodic =
            peek_trainer_state_metadata(&continuous.join("checkpoints/step-000001")).unwrap();
        assert_eq!(periodic.checkpoint_id, first_state.checkpoint_id);
        assert_eq!(
            periodic.preference_objective,
            first_state.preference_objective
        );
        assert_eq!(first_state.completed_steps, 1);
        let resumed = [
            &args[..],
            &["--resume", a, "--out", b, "--telemetry-jsonl", log],
        ]
        .concat();
        for flag in [
            "--loss=cdpo",
            "--loss=dpo",
            "--beta=0.9",
            "--label-smoothing=0.1",
            "--vfdpo-alpha=0.2",
            "--rollouts-per-step=1",
            "--rollout-max-tokens=5",
            "--rollout-temp=1",
            "--rollout-seed=43",
        ] {
            refuses(&[&resumed[..], &[flag, MISSING]].concat(), MISMATCH);
            assert!(!second.exists());
        }

        let ref_meta = first.join("dpo_ref_meta.json");
        let original_meta = fs::read_to_string(&ref_meta).unwrap();
        fs::write(
            &ref_meta,
            format!(
                r#"{{"pi_ref":"init_adapter","init_adapter_sha256":"{}"}}"#,
                "a".repeat(64)
            ),
        )
        .unwrap();
        refuses(
            &[&resumed[..], &[MISSING]].concat(),
            "VfDPO requires a detached base reference",
        );
        fs::write(&ref_meta, original_meta).unwrap();

        let cfg_path = base.join("config.json");
        let original_cfg = fs::read_to_string(&cfg_path).unwrap();
        fs::write(&cfg_path, original_cfg.replace("[7,7,2,999]", "[8]")).unwrap();
        refuses(&[&resumed[..], &[m]].concat(), MISMATCH);
        fs::write(cfg_path, original_cfg).unwrap();

        let state_path = first.join("trainer_state.json");
        let original_state = fs::read_to_string(&state_path).unwrap();
        for broken in [
            original_state.replace("\"rng_version\":1", "\"rng_version\":2"),
            original_state.replace("\"stop_ids\":[2,7]", "\"stop_ids\":[7,2]"),
            original_state.replace("\"alpha_bits\":", "\"other\":"),
            original_state.replace(
                "\"label_smoothing_bits\":0",
                "\"label_smoothing_bits\":2147483648",
            ),
            original_state.replace("\"temp_bits\":1061158912", "\"temp_bits\":1065353216"),
            original_state.replace(
                "\"schedule\":\"exact-cacheless-prefix-v1\"",
                "\"schedule\":\"fast-native-kv-v1\"",
            ),
            original_state.replace(
                "\"schedule\":\"exact-cacheless-prefix-v1\"",
                "\"fast_schedule_id\":\"bad\",\"schedule\":\"exact-cacheless-prefix-v1\"",
            ),
        ] {
            assert_ne!(broken, original_state);
            fs::write(&state_path, broken).unwrap();
            // Tail-EMA checks may classify a changed checkpoint ID as an invalid EMA generation.
            let (status, stdout, stderr) = run_code(&[&resumed[..], &[MISSING]].concat());
            assert_eq!((status, stdout.as_str()), (Some(2), ""));
            assert!(
                stderr.contains(MISMATCH) || stderr.contains("invalid EMA state"),
                "{stderr}"
            );
            assert!(!second.exists());
        }
        fs::write(state_path, original_state).unwrap();

        let (code, stdout, stderr) =
            run_code(&["lora-train", "--resume", a, "--out", b, "--cpu", MISSING]);
        assert_eq!(
            (code, stdout.as_str(), stderr.as_str()),
            (
                Some(2),
                "",
                "lora-train: --resume does not support checkpoints with a preference_objective\n"
            )
        );
        success(
            &[
                &resumed[..],
                &["--label-smoothing=0", "--exact-rollouts", m],
            ]
            .concat(),
        );
        let last = peek_trainer_state_metadata(&second).unwrap();
        assert_eq!(last.completed_steps, 2);
        assert_eq!(
            last.checkpoint_id,
            peek_trainer_state_metadata(&continuous)
                .unwrap()
                .checkpoint_id
        );
        assert_eq!(last.preference_objective, first_state.preference_objective);
        let events = read_jsonl(&telemetry);
        let updates = events
            .iter()
            .filter(|e| e.get("event").and_then(Json::as_str) == Some("opt_step"))
            .collect::<Vec<_>>();
        assert_eq!(updates.len(), 2);
        for (i, update) in updates.into_iter().enumerate() {
            assert_eq!(
                update.get("opt_step").and_then(Json::as_u64),
                Some(i as u64 + 1)
            );
            assert_eq!(
                update.get("schedule").and_then(Json::as_str),
                Some("exact-cacheless-prefix-v1")
            );
            assert_eq!(update.get("T").and_then(Json::as_f64), Some(0.75));
            assert!(
                update
                    .get("N")
                    .and_then(Json::as_u64)
                    .is_some_and(|n| (2..=8).contains(&n))
            );
            for key in ["kl_t1_t2_est", "p99_abs_logp_drift"] {
                let value = update.get(key).unwrap();
                assert_eq!(value.to_json(), "0.0");
                assert_eq!(value.as_f64().unwrap().to_bits(), 0);
            }
        }

        let cdpo = work.join("cdpo");
        let c = cdpo.to_str().unwrap();
        success(
            &[
                &args[..],
                &[
                    "--loss=cdpo",
                    "--label-smoothing=0.125",
                    "--init-adapter",
                    a,
                    "--ref-from-init-adapter",
                    "--steps=2",
                    "--max-steps-this-run=1",
                    "--out",
                    c,
                    m,
                ],
            ]
            .concat(),
        );
        let manifest = peek_trainer_state_metadata(&cdpo).unwrap();
        assert!(matches!(
            manifest.preference_objective,
            Some(PreferenceObjective::Cdpo {
                reference: rustymetal::lora::checkpoint::PreferenceReferenceKind::InitCache,
                ..
            })
        ));
        refuses(
            &[
                &args[..],
                &["--resume", c, "--loss=vfdpo", "--out", b, MISSING],
            ]
            .concat(),
            MISMATCH,
        );
        refuses(
            &[
                &args[..],
                &["--resume", c, "--no-ref-cache", "--out", b, MISSING],
            ]
            .concat(),
            "--no-ref-cache cannot be combined with --resume on a checkpoint anchored to pi_ref = init_adapter",
        );
        cache_admission::check_resume_headers(&work, &base, &data, &first, &cdpo);
        let cdpo_resumed = work.join("cdpo_continued");
        success(
            &[
                &args[..],
                &["--resume", c, "--out", cdpo_resumed.to_str().unwrap(), m],
            ]
            .concat(),
        );
        #[cfg(target_os = "macos")]
        fast_resume::check(&work, m, p);
        refuse_nonfinite_without_step(&base, p, &work);
    }
}
