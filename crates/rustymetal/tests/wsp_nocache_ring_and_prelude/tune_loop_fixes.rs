use super::{
    TELEMETRY_LOCK,
    tmp_path::TmpPath,
    tune_loop::{fixture, fixture_with_two_router_experts},
};
use rustymetal::wsp::{
    CachePreludeOpts, PreludeModelSpec, TuneLoopOpts, run_streaming_prelude_dir,
    run_streaming_tune_loop, run_streaming_tune_loop_with_hooks, save_lowrank_edit_v1_atomic,
    save_prelude_atomic,
};
use rustymetal::{Device, Error, json, safetensors};
use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::Path;

fn export_fixture(tmp: &Path) -> TuneLoopOpts {
    let (mut opts, _, _) = fixture(tmp);
    opts.export_shards = true;
    opts.loop_scales = vec![0.0];
    opts.coda_scales = vec![0.0];
    opts.mtp_scales = vec![0.0];
    opts
}

#[test]
fn tune_loop_router_guard_reports_divergence_at_the_exact_threshold() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "router-divergence");
    let (mut opts, _, _) = fixture_with_two_router_experts(&tmp);
    opts.loop_scales = vec![200.0];
    opts.coda_scales = vec![200.0];
    opts.mtp_scales = vec![200.0];
    opts.max_kl = f64::MAX;
    let wide = run_streaming_tune_loop(&opts).unwrap();
    let mean = wide.candidates[0].router_d_js_nats;
    assert!(
        mean > 0.0 && mean < 1.0,
        "expected nonzero MoE drift, got {mean}"
    );

    let between = f64::midpoint(mean, reference::ops::sqrt_f64(mean));
    assert!(mean < between && between < reference::ops::sqrt_f64(mean));
    for max in [between, mean] {
        opts.max_router_d_js = max;
        let passing = run_streaming_tune_loop(&opts).unwrap();
        assert!(passing.candidates[0].passed);
        assert_eq!(passing.candidates[0].router_d_js_nats, mean);
    }

    // An acceptance boundary one f64 ULP lower proves the reported number
    // is the divergence tested by the guard.
    opts.max_router_d_js = mean.next_down();
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(msg) if msg == "wsp tune-loop: no candidate passed all acceptance guards")
    );
    let report =
        json::parse_bytes(&fs::read(opts.out_dir.join("tune_loop_report.json")).unwrap()).unwrap();
    let candidate = &report.get("candidates").unwrap().as_array().unwrap()[0];
    assert_eq!(candidate.get("passed").unwrap().as_bool(), Some(false));
    assert_eq!(
        candidate.get("router_d_js_nats").unwrap().as_f64(),
        Some(mean)
    );
}

#[test]
fn tune_loop_grid_preflight_and_fallible_candidate_reservation() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "grid-budget");
    let (mut opts, _, _) = fixture(&tmp);
    let defaults = TuneLoopOpts::default();
    opts.loop_scales = defaults.loop_scales;
    opts.coda_scales = defaults.coda_scales;
    opts.mtp_scales = defaults.mtp_scales;
    assert_eq!(run_streaming_tune_loop(&opts).unwrap().candidates.len(), 24);

    opts.out_dir = tmp.join("refused");
    let oversized = (0..4096).map(|n| n as f32).collect::<Vec<_>>();
    opts.loop_scales = oversized.clone();
    opts.coda_scales = oversized.clone();
    opts.mtp_scales = oversized;
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(matches!(err, Error::Unsupported(msg) if msg.contains("preflight: REFUSED:")));
    assert!(!opts.out_dir.exists());

    // At least 40 bytes per record makes this product exceed isize::MAX bytes.
    let impossible = (0..700_000).map(|n| n as f32).collect::<Vec<_>>();
    opts.loop_scales = impossible.clone();
    opts.coda_scales = impossible.clone();
    opts.mtp_scales = impossible;
    opts.skip_preflight = true;
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(msg) if msg.starts_with(
            "wsp tune-loop: cannot reserve 343000000000000000 scale grid candidates: "
        ))
    );
    assert!(!opts.out_dir.exists());

    let overflowing = (0..2_650_000).map(|n| n as f32).collect::<Vec<_>>();
    opts.loop_scales = overflowing.clone();
    opts.coda_scales = overflowing.clone();
    opts.mtp_scales = overflowing;
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(msg) if msg ==
        "wsp tune-loop: scale grid cardinality overflow"
    ));
    assert!(!opts.out_dir.exists());
}

#[test]
fn tune_loop_export_uses_scored_inputs_during_transient_symlink_swaps() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "scored-fds");
    let (mut opts, _, _) = fixture(&tmp);
    opts.export_shards = true;
    opts.loop_scales = vec![0.5];
    opts.coda_scales = vec![1.0];
    opts.mtp_scales = vec![0.5];
    let expected = tmp.join("expected");
    opts.out_dir = expected.clone();
    run_streaming_tune_loop(&opts).unwrap();
    let inputs = [
        "s1.safetensors",
        "config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
    ];
    let original = tmp.join("verified");
    let substitute = tmp.join("substitute");
    fs::create_dir(&original).unwrap();
    fs::create_dir(&substitute).unwrap();
    for name in inputs {
        let path = opts.model_dir.join(name);
        fs::rename(&path, original.join(name)).unwrap();
        symlink(original.join(name), &path).unwrap();
        if name.ends_with(".safetensors") {
            let mut bytes = fs::read(original.join(name)).unwrap();
            bytes[0] ^= 1;
            *bytes.last_mut().unwrap() ^= 1;
            fs::write(substitute.join(name), bytes).unwrap();
        } else {
            fs::write(substitute.join(name), b"{}").unwrap();
        }
    }
    let repoint = |to: &Path| {
        for name in inputs {
            let path = opts.model_dir.join(name);
            fs::remove_file(&path).unwrap();
            symlink(to.join(name), path).unwrap();
        }
    };
    for force in [false, true] {
        opts.copy_shards = force;
        opts.out_dir = tmp.join(if force { "copy" } else { "cow" });
        let mut swapped = false;
        run_streaming_tune_loop_with_hooks(
            &opts,
            |_, _, _| Ok(()),
            |event| {
                if event == "before_patch_planning" {
                    repoint(&substitute);
                    swapped = true;
                }
                if event == "after_shards_synced" {
                    assert!(swapped);
                    repoint(&original);
                    swapped = false;
                }
                Ok(())
            },
        )
        .unwrap();
        assert!(!swapped);
        for name in inputs {
            assert_eq!(
                fs::read(opts.out_dir.join(name)).unwrap(),
                fs::read(expected.join(name)).unwrap(),
                "{name}, forced copy: {force}"
            );
        }
    }
}

#[test]
fn tune_loop_export_rejects_in_place_shard_mutation_before_and_after_staging() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for when in ["before_shard_staging", "before_dir_publish"] {
        let tmp = TmpPath::dir("wsp-tune-loop", when);
        let opts = export_fixture(&tmp);
        let path = opts.model_dir.join("s1.safetensors");
        let err = run_streaming_tune_loop_with_hooks(
            &opts,
            |_, _, _| Ok(()),
            |event| {
                if event == when {
                    fs::OpenOptions::new()
                        .append(true)
                        .open(&path)
                        .unwrap()
                        .write_all(&[0])
                        .unwrap();
                }
                Ok(())
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(msg) if msg == format!(
            "wsp tune-loop: checkpoint shard changed: {}", path.canonicalize().unwrap().display()
        )));
        assert!(!opts.out_dir.exists());
    }
}

#[test]
fn tune_loop_export_parent_fsync_failure_rolls_back_only_its_own_directory() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "post-rename-sync");
    let mut opts = export_fixture(&tmp);
    let moved = tmp.join("moved");
    let shard = opts.model_dir.join("s1.safetensors");
    let original = fs::read(&shard).unwrap();
    for (errno, replace) in [(5, false), (28, false), (5, true)] {
        opts.out_dir = tmp.join(format!("out-{errno}-{replace}"));
        let os_error = std::io::Error::from_raw_os_error(errno).to_string();
        let err = run_streaming_tune_loop_with_hooks(
            &opts,
            |_, _, _| Ok(()),
            |event| {
                if event == "parent_dir_sync" {
                    assert!(opts.out_dir.join("tune_loop_report.json").is_file());
                    if replace {
                        fs::rename(&opts.out_dir, &moved).unwrap();
                        fs::create_dir(&opts.out_dir).unwrap();
                        fs::write(opts.out_dir.join("foreign"), b"keep").unwrap();
                    }
                    return Err(Error::Io(os_error.clone()));
                }
                Ok(())
            },
        )
        .unwrap_err();
        let mut expected = format!("{}: {os_error}", tmp.canonicalize().unwrap().display());
        if replace {
            let path = tmp
                .canonicalize()
                .unwrap()
                .join(opts.out_dir.file_name().unwrap());
            expected.push_str(&format!(
                "; rollback refused or failed for {}: published directory identity changed",
                path.display()
            ));
        }
        assert!(matches!(err, Error::Io(msg) if msg == expected));
        if replace {
            assert_eq!(fs::read(opts.out_dir.join("foreign")).unwrap(), b"keep");
            assert!(moved.join("tune_loop_report.json").is_file());
        } else {
            assert!(!opts.out_dir.exists());
        }
        assert_eq!(fs::read(&shard).unwrap(), original);
    }
}

#[test]
fn tune_loop_mtp_targets_require_a_shifted_token() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "one-token-prelude");
    let (opts, _, _) = fixture(&tmp);
    let prompts_path = tmp.join("single.jsonl");
    fs::write(&prompts_path, "{\"prompt\":\"a\"}\n").unwrap();
    let x0_path = tmp.join("single.safetensors");
    run_streaming_prelude_dir(&CachePreludeOpts {
        model_dir: opts.model_dir.clone(),
        prompts_path,
        out_path: x0_path.clone(),
        slot: None,
        batch_size: 1,
        seq_len: 1,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    let opts = TuneLoopOpts { x0_path, ..opts };
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(msg) if msg ==
        "wsp tune-loop: MTP edit targets require a prelude seq_len of at least 2"
    ));
    assert!(!opts.out_dir.exists());
}

#[test]
fn tune_loop_rejects_dense_shared_expert_targets_and_integer_head() {
    let _lock = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("wsp-tune-loop", "incompatible-tensors");
    let (opts, mut edit, mut prelude) = fixture(&tmp);
    let config_path = opts.model_dir.join("config.json");
    let config = fs::read_to_string(&config_path).unwrap();
    let bind = |prelude: &mut rustymetal::wsp::PreludeBundle,
                edit: &mut rustymetal::wsp::LowRankEditV1| {
        let spec = PreludeModelSpec::from_safetensors_dir_header_only(&opts.model_dir).unwrap();
        prelude.meta.w0_sha256 = spec.w0_sha256.clone();
        edit.meta.w0_sha256 = spec.w0_sha256;
        save_prelude_atomic(&opts.x0_path, prelude, &[]).unwrap();
        save_lowrank_edit_v1_atomic(&opts.edits_path, edit, &[]).unwrap();
    };
    fs::write(
        &config_path,
        config.replace(
            "\"first_k_dense_replace\": 1",
            "\"first_k_dense_replace\": 2",
        ),
    )
    .unwrap();
    bind(&mut prelude, &mut edit);
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(msg) if msg ==
        "wsp lowrank-edit: missing, aliased or incompatible target \"model.layers.1.mlp.shared_experts.down_proj.weight\""
    ));
    assert!(!opts.out_dir.exists());

    fs::write(&config_path, config).unwrap();
    let shard = opts.model_dir.join("s2.safetensors");
    let st = safetensors::SafeTensors::open(&shard, Device::Cpu).unwrap();
    let tensors: Vec<_> = st
        .tensors()
        .iter()
        .map(|t| {
            let (dtype, bytes) = if t.name == "lm_head.weight" {
                (
                    "U32".to_owned(),
                    vec![0u8; t.shape.iter().product::<usize>() * 4],
                )
            } else {
                (t.dtype.clone(), st.raw_bytes(&t.name).unwrap())
            };
            (t.name.clone(), dtype, t.shape.clone(), bytes)
        })
        .collect();
    let tensor_refs: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            (
                name.as_str(),
                dtype.as_str(),
                shape.as_slice(),
                bytes.as_slice(),
            )
        })
        .collect();
    let metadata: Vec<_> = st
        .metadata()
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let raw = safetensors::encode_raw_safetensors(&tensor_refs, &metadata).unwrap();
    drop(st);
    fs::write(shard, raw).unwrap();
    bind(&mut prelude, &mut edit);
    let err = run_streaming_tune_loop(&opts).unwrap_err();
    assert!(matches!(err, Error::Format(msg) if msg ==
        "wsp tune-loop: missing or incompatible tensor \"lm_head.weight\""
    ));
    assert!(!opts.out_dir.exists());
}
