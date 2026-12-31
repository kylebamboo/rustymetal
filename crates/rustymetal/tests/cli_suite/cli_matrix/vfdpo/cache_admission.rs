use super::{MISMATCH, refuses, run_code, success};
use std::fs;
use std::path::{Path, PathBuf};

const OVERLAP: &str = "--cache-ref-logprobs path overlaps a training input or output";
const CACHE_FLAG: &str = "--cache-ref-logprobs";

pub(super) fn check_writable_paths(
    work: &Path,
    base: &[&str],
    model: &Path,
    data: &Path,
    out: &Path,
) {
    let model_arg = model.to_str().unwrap();
    let run = |destination: &Path, flags: &[&str], overlap| {
        let args = [
            base,
            flags,
            &[
                CACHE_FLAG,
                destination.to_str().unwrap(),
                "--rollout-max-tokens=2",
            ],
            &["--exact-rollouts", model_arg],
        ]
        .concat();
        if overlap {
            refuses(&args, OVERLAP);
        } else {
            let report = success(&args);
            assert!(
                report.contains("online bytes (exact-cacheless-prefix-v1)"),
                "{report}"
            );
        }
    };
    let merged = work.join("merged");
    let init = work.join("init");
    let sentinel = work.join("yield");
    for (candidate, flags) in [
        (model.to_owned(), vec!["--rewrite-ref-logprobs"]),
        (data.to_owned(), vec!["--rewrite-ref-logprobs"]),
        (out.to_owned(), vec![]),
        (out.join("trainer_state.json"), vec![]),
        (out.join("adapter_model.safetensors"), vec![]),
        (out.join("optimizer_state.safetensors"), vec![]),
        (out.join("dpo_ref_meta.json"), vec![]),
        (out.join("ema/adapter_config.json"), vec![]),
        (
            out.join("checkpoints/step-000001/adapter_config.json"),
            vec![],
        ),
        (
            merged.join("model.safetensors"),
            vec!["--save-merged", merged.to_str().unwrap()],
        ),
        (
            init.join("adapter_config.json"),
            vec!["--init-adapter", init.to_str().unwrap(), "--allow-base-ref"],
        ),
        (
            sentinel.clone(),
            vec!["--yield-on-file", sentinel.to_str().unwrap()],
        ),
    ] {
        run(&candidate, &flags, true);
    }

    // Preflight must reserve these aliases even before the output tree exists.
    let case_variant_out = out.with_file_name(out.file_name().unwrap().to_ascii_uppercase());
    assert_ne!(out, case_variant_out);
    assert!(!out.exists());
    for candidate in [
        out.join("Trainer_State.json"),
        out.join("Checkpoints/ref.safetensors"),
        out.join("Ema/ref.safetensors"),
        case_variant_out.join("trainer_state.json"),
        case_variant_out.clone(),
    ] {
        assert!(!candidate.exists());
        run(&candidate, &[], true);
    }

    let alias = work.join("pairs_alias.safetensors");
    let original = fs::read(data).unwrap();
    fs::hard_link(data, &alias).unwrap();
    run(&alias, &["--rewrite-ref-logprobs"], true);
    assert_eq!(fs::read(data).unwrap(), original);
    assert_eq!(fs::read(alias).unwrap(), original);

    // A cache can be created below --out without aliasing a checkpoint artifact.
    run(&out.join("custom/refs.safetensors"), &[], false);
    run(&case_variant_out.join("Checkpoints-custom/refs.safetensors"), &[], false);
    assert!(!out.exists());
}

fn auto_cache(dir: &Path) -> PathBuf {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("ref_nlls_")
        })
        .unwrap()
}

fn header_only_model(work: &Path, source: &Path) -> PathBuf {
    let model = work.join("header_only_resume_model");
    fs::create_dir(&model).unwrap();
    for file in ["config.json", "tokenizer.json"] {
        fs::copy(source.join(file), model.join(file)).unwrap();
    }
    let mut weights = fs::read(source.join("model.safetensors")).unwrap();
    // Keep a valid safetensors header, but remove a required trunk parameter from its index.
    let needle = b"model.layers.0.self_attn.q_proj.weight";
    let offset = weights
        .windows(needle.len())
        .position(|window| window == needle)
        .unwrap();
    weights[offset] = b'x';
    fs::write(model.join("model.safetensors"), weights).unwrap();
    model
}

fn bad_cache(args: &[&str], reason: &str) {
    let (status, stdout, stderr) = run_code(args);
    assert!(
        matches!(status, Some(1 | 2)),
        "{args:?}: {status:?}: {stderr}"
    );
    assert_eq!(stdout, "");
    assert!(
        stderr.contains(CACHE_FLAG) && stderr.contains(reason),
        "{args:?}: {stderr}"
    );
    assert!(!stderr.contains("loaded in"), "{stderr}");
}

pub(super) fn check_resume_headers(
    work: &Path,
    base: &Path,
    data: &Path,
    detached: &Path,
    attached: &Path,
) {
    let model = header_only_model(work, base);
    let out = work.join("cache-admission-out");
    let cache_vfdpo = auto_cache(detached);
    let cache_cdpo = auto_cache(attached);
    let corrupt = work.join("truncated.safetensors");
    fs::write(&corrupt, b"bad").unwrap();
    let missing = work.join("missing.safetensors");

    for (session, matching, wrong_anchor) in [
        (detached, &cache_vfdpo, &cache_cdpo),
        (attached, &cache_cdpo, &cache_vfdpo),
    ] {
        let args = [
            "dpo-train",
            "--cpu",
            "--raw",
            "--skip-preflight",
            "--data",
            data.to_str().unwrap(),
            "--resume",
            session.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            model.to_str().unwrap(),
        ];
        let dry = [&args[..], &["--preflight-only"]].concat();
        let alternate = work.join("alternate.safetensors");
        fs::copy(matching, &alternate).unwrap();

        let check_cache = |args: &[&str], path: &Path, reason| {
            bad_cache(
                &[args, &[CACHE_FLAG, path.to_str().unwrap()]].concat(),
                reason,
            );
        };
        for run in [&args[..], dry.as_slice()] {
            check_cache(run, &corrupt, "file shorter than the 8-byte header length");
            check_cache(run, wrong_anchor, "cache key mismatch on pi_ref");
        }
        let matching_arg = [CACHE_FLAG, alternate.to_str().unwrap()];
        success(&[&dry[..], &matching_arg].concat());
        let valid = fs::read(matching).unwrap();
        fs::write(matching, b"bad").unwrap();
        bad_cache(&dry, "file shorter than the 8-byte header length");
        fs::write(matching, valid).unwrap();
        success(&dry);

        let mut wrong_pair_digest = fs::read(&alternate).unwrap();
        *wrong_pair_digest.last_mut().unwrap() ^= 1;
        fs::write(&alternate, wrong_pair_digest).unwrap();
        check_cache(&dry, &alternate, "cache key mismatch on pair_sha256[0]");
        fs::copy(matching, &alternate).unwrap();

        let changed_data = work.join("changed-pair.jsonl");
        fs::write(
            &changed_data,
            "{\"prompt\":\"abc\",\"chosen\":\"df\",\"rejected\":\"fghij\"}\n",
        )
        .unwrap();
        let changed = dry
            .iter()
            .map(|arg| {
                if *arg == data.to_str().unwrap() {
                    changed_data.to_str().unwrap()
                } else {
                    arg
                }
            })
            .collect::<Vec<_>>();
        check_cache(&changed, &alternate, "cache key mismatch on dataset_sha256");

        if session == detached {
            refuses(&[&dry[..], &["--steps=3"]].concat(), MISMATCH);
            success(&[&dry[..], &[CACHE_FLAG, missing.to_str().unwrap()]].concat());
            success(
                &[
                    &dry[..],
                    &[
                        CACHE_FLAG,
                        corrupt.to_str().unwrap(),
                        "--rewrite-ref-logprobs",
                    ],
                ]
                .concat(),
            );
            refuses(
                &[
                    &dry[..],
                    &[
                        CACHE_FLAG,
                        session.join("trainer_state.json").to_str().unwrap(),
                        "--rewrite-ref-logprobs",
                    ],
                ]
                .concat(),
                OVERLAP,
            );
            let in_place = dry
                .iter()
                .map(|arg| {
                    if *arg == out.to_str().unwrap() {
                        session.to_str().unwrap()
                    } else {
                        arg
                    }
                })
                .collect::<Vec<_>>();
            let local_cache = session.join("local-ref.safetensors");
            success(
                &[
                    &in_place[..],
                    &["--steps=2", CACHE_FLAG, local_cache.to_str().unwrap()],
                ]
                .concat(),
            );
            assert!(!local_cache.exists());
            assert_eq!(fs::read(&corrupt).unwrap(), b"bad");
            assert!(!missing.exists());
        } else {
            let expected = format!(
                "cannot recompute pi_ref = init_adapter reference logprobs during --resume (cache missing at {}); pass --cache-ref-logprobs <file> pointing to the step-0 cache",
                missing.display()
            );
            refuses(
                &[&dry[..], &[CACHE_FLAG, missing.to_str().unwrap()]].concat(),
                &expected,
            );
        }
        assert!(!out.exists());
    }
}
