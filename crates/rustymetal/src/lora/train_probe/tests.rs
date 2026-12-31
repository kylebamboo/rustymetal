#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::budget::{MAX_PROBE_SWAP_DELTA_BYTES, ProbeBudget, ProbeLiveTelemetry};
use super::profile::{
    TRAIN_PROFILE_MAX_BYTES, TrainProfileV1, read_train_profile, resolve_profile_dir_from,
    revalidate_cached_profile, train_profile_path, write_train_profile_atomic,
    write_train_profile_atomic_with_hook,
};
use super::profile_key::TrainProfileKeyInputs;
use super::selection::{
    PhaseBAnchorSample, PhaseBFloorModel, PhaseCFinalist, PhaseCTrialResult, TrialAbort,
    TrialStepObservation, build_phase_c_finalists, run_phase_c_trials, trial_is_better,
};
use crate::lora::checkpoint::write_atomic_file_checked;
use crate::preflight::{Facts, Level, Need};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rmx-train-probe-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn gib(n: u64) -> u64 {
    n << 30
}

fn mib(n: u64) -> u64 {
    n << 20
}

fn sample_facts(wired_gib: u64, ram_gib: u64) -> Facts {
    Facts {
        gpu: "Apple M3 Ultra".into(),
        recommended_working_set: gib(wired_gib),
        physical_memory: Some(gib(ram_gib)),
        wired_limit_mb: Some(wired_gib * 1024),
        wired_limit_bytes: Some(gib(wired_gib)),
        reclaimable_bytes: Some(gib(ram_gib)),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    }
}

#[test]
fn phase_b_floor_and_full_width_finalists() {
    // 1. Anchor deduplication at L <= 1 and delta_n = (L / 2).clamp(1, 4).
    assert_eq!(PhaseBFloorModel::anchor_counts(1), vec![1]);
    assert_eq!(PhaseBFloorModel::anchor_counts(2), vec![2, 1]);
    assert_eq!(PhaseBFloorModel::anchor_counts(6), vec![6, 3]);
    assert_eq!(PhaseBFloorModel::anchor_counts(12), vec![12, 8]);
    assert_eq!(PhaseBFloorModel::anchor_counts(32), vec![32, 28]);

    // 2. Monotone floor raiser: ratio clamped to [1.0, 4.0], zero denominator ignored, never lowers,
    //    and observed anchor delta preserved even if ratio > 4x.
    let samples = vec![
        PhaseBAnchorSample {
            ckpt_layers: 8,
            probe_width: 512,
            analytical_transient_bytes: mib(100),
            measured_delta_bytes: mib(50), // ratio 0.5 -> clamped to 1.0 (never lowers!)
            step_peak_bytes: gib(1) + mib(50),
        },
        PhaseBAnchorSample {
            ckpt_layers: 4,
            probe_width: 512,
            analytical_transient_bytes: 0, // degenerate 0 denominator -> ignored for ratio
            measured_delta_bytes: mib(600),
            step_peak_bytes: gib(1) + mib(600),
        },
    ];
    let floor = PhaseBFloorModel::from_samples(samples, gib(1));
    assert_eq!(floor.gamma_heap, 1.0);
    // At width >= 512, ckpt <= 4, observed anchor delta 600 MiB acts as floor even when analytical is 100 MiB!
    assert_eq!(
        floor.projected_peak_bytes(1, 1024, 4, mib(100)),
        gib(1) + mib(600)
    );
    // At ckpt = 8 (> 4), anchor 4 does not apply, anchor 8 has 50 MiB < 100 MiB so analytical 100 MiB holds.
    assert_eq!(
        floor.projected_peak_bytes(1, 1024, 8, mib(100)),
        gib(1) + mib(100)
    );

    // Ratio clamping above 4x:
    let high_samples = vec![PhaseBAnchorSample {
        ckpt_layers: 8,
        probe_width: 512,
        analytical_transient_bytes: mib(100),
        measured_delta_bytes: mib(700), // 7x -> gamma_heap clamped to 4.0, anchor floor 700 MiB kept!
        step_peak_bytes: gib(1) + mib(700),
    }];
    let high_floor = PhaseBFloorModel::from_samples(high_samples, gib(1));
    assert_eq!(high_floor.gamma_heap, 4.0);
    assert_eq!(
        high_floor.projected_peak_bytes(1, 1024, 8, mib(200)),
        gib(1) + mib(800) // 200 * 4 = 800 > 700
    );
    assert_eq!(
        high_floor.projected_peak_bytes(1, 1024, 8, mib(100)),
        gib(1) + mib(700) // observed anchor floor 700 > 100 * 4
    );

    // 3. Phase C finalist builder: N=0, largest admissible 0 < N <= L/2, N=L, pinned batch,
    //    Dynamic-NTK filter, ascending predicted memory order & tie-breaking.
    let facts = sample_facts(10, 16);
    let snap = ProbeLiveTelemetry {
        alloc_live_bytes: gib(1),
        alloc_step_peak_bytes: gib(1),
        metal_allocated_bytes: gib(1),
        self_phys_footprint_bytes: Some(gib(1)),
        swap_used_bytes: Some(0),
    };
    let budget = ProbeBudget::initialize("lora-train", &facts, snap, Some(gib(4))).unwrap();
    let unit_floor = PhaseBFloorModel::from_samples(vec![], gib(1));
    // Transient = B * (10 - ckpt) * 200 MiB. Budget = 4 GiB, 94% = 3.76 GiB = 3850 MiB, static = 1024 MiB -> headroom ~2826 MiB.
    let finalists = build_phase_c_finalists(
        8,
        1024,
        None,
        &budget,
        &unit_floor,
        &facts,
        |b| b <= 3, // NTK forbids B=4
        |b, ckpt| {
            let transient = (b as u64) * ((10 - ckpt) as u64) * mib(200);
            let need = Need {
                base_weight_bytes: gib(1),
                trainable_state_bytes: 0,
                activation_bytes: transient,
                pool_bytes: 0,
            };
            Ok((need, transient))
        },
    )
    .unwrap();
    assert_eq!(finalists.len(), 3);
    // All finalists must obey NTK (B <= 3) and be sorted by ascending predicted_peak_bytes.
    for f in &finalists {
        assert!(f.batch <= 3);
    }
    assert!(finalists.windows(2).all(|w| {
        (w[0].predicted_peak_bytes, w[0].batch, w[0].ckpt_layers)
            <= (w[1].predicted_peak_bytes, w[1].batch, w[1].ckpt_layers)
    }));
    // Slot for N=8 should pick B=3 (3 * 2 * 200 = 1200 MiB); N=4 picks B=2 (2 * 6 * 200 = 2400 MiB); N=0 picks B=1 (1 * 10 * 200 = 2000 MiB).
    assert!(finalists.iter().any(|f| f.ckpt_layers == 8 && f.batch == 3));
    assert!(finalists.iter().any(|f| f.ckpt_layers == 4 && f.batch == 2));
    assert!(finalists.iter().any(|f| f.ckpt_layers == 0 && f.batch == 1));

    // Pinned batch = 2 must only produce candidates with batch == 2.
    let pinned = build_phase_c_finalists(
        8,
        1024,
        Some(2),
        &budget,
        &unit_floor,
        &facts,
        |_| true,
        |b, ckpt| {
            let transient = (b as u64) * ((10 - ckpt) as u64) * mib(200);
            Ok((
                Need {
                    base_weight_bytes: gib(1),
                    trainable_state_bytes: 0,
                    activation_bytes: transient,
                    pool_bytes: 0,
                },
                transient,
            ))
        },
    )
    .unwrap();
    assert!(!pinned.is_empty());
    assert!(pinned.iter().all(|f| f.batch == 2));
}

#[test]
fn live_limits_and_climb_stop() {
    let facts = sample_facts(10, 16);

    fn invalid_arg_msg(err: crate::Error) -> String {
        match err {
            crate::Error::InvalidArgument(msg) => msg,
            other => panic!("expected Error::InvalidArgument, got {other:?}"),
        }
    }

    // 1. Missing Metal wired ceiling -> exact pinned error.
    let no_ceiling = Facts {
        cpu: false,
        recommended_working_set: 0,
        wired_limit_mb: None,
        wired_limit_bytes: None,
        ..sample_facts(10, 16)
    };
    let err = invalid_arg_msg(
        ProbeBudget::initialize("lora-train", &no_ceiling, ProbeLiveTelemetry::default(), None)
            .unwrap_err(),
    );
    assert_eq!(
        err,
        "lora-train: training autotune could not determine Metal memory ceiling"
    );

    // 2. Exact 94% static headroom edge: == 94% admissible, 94% + 1 refused.
    let budget_bytes = 1000 * mib(1); // 1000 MiB exact
    let ok_94 = ProbeLiveTelemetry {
        alloc_live_bytes: 940 * mib(1),
        metal_allocated_bytes: 940 * mib(1),
        self_phys_footprint_bytes: Some(940 * mib(1)),
        swap_used_bytes: None,
        alloc_step_peak_bytes: 940 * mib(1),
    };
    let b = ProbeBudget::initialize("lora-train", &facts, ok_94, Some(budget_bytes)).unwrap();
    assert!(b.swap_unavailable);
    assert!(b.projection_admissible(940 * mib(1)));
    assert!(!b.projection_admissible(940 * mib(1) + 1));

    let bad_94 = ProbeLiveTelemetry {
        alloc_live_bytes: 940 * mib(1) + 1,
        ..ok_94
    };
    let err = invalid_arg_msg(
        ProbeBudget::initialize("lora-train", &facts, bad_94, Some(budget_bytes)).unwrap_err(),
    );
    assert!(
        err.starts_with("lora-train: training autotune refused: insufficient safe memory headroom ("),
        "got: {err}"
    );

    // 3. Exact 95% live peak & 256 MiB swap equality edges.
    let base_snap = ProbeLiveTelemetry {
        alloc_live_bytes: 100 * mib(1),
        metal_allocated_bytes: 100 * mib(1),
        self_phys_footprint_bytes: Some(100 * mib(1)),
        swap_used_bytes: Some(50 * mib(1)),
        alloc_step_peak_bytes: 100 * mib(1),
    };
    let mut live_b = ProbeBudget::initialize("dpo-train", &facts, base_snap, Some(budget_bytes)).unwrap();
    let edge_ok = ProbeLiveTelemetry {
        alloc_step_peak_bytes: 950 * mib(1),
        metal_allocated_bytes: 950 * mib(1),
        self_phys_footprint_bytes: Some(950 * mib(1)),
        swap_used_bytes: Some(50 * mib(1) + MAX_PROBE_SWAP_DELTA_BYTES),
        alloc_live_bytes: 100 * mib(1),
    };
    assert!(live_b.check_live_limits(edge_ok).is_ok());
    assert!(
        live_b
            .check_live_limits(ProbeLiveTelemetry {
                alloc_step_peak_bytes: 950 * mib(1) + 1,
                ..edge_ok
            })
            .is_err()
    );
    assert!(
        live_b
            .check_live_limits(ProbeLiveTelemetry {
                self_phys_footprint_bytes: Some(950 * mib(1) + 1),
                ..edge_ok
            })
            .is_err()
    );
    assert!(
        live_b
            .check_live_limits(ProbeLiveTelemetry {
                swap_used_bytes: Some(50 * mib(1) + MAX_PROBE_SWAP_DELTA_BYTES + 1),
                ..edge_ok
            })
            .is_err()
    );

    // 4. Zero finalists -> exact pinned error.
    let err = invalid_arg_msg(
        run_phase_c_trials(
            "lora-train",
            8,
            &[],
            &mut live_b,
            Some(budget_bytes),
            || (facts.clone(), base_snap),
            |_, _, _| unreachable!(),
            |_| {},
        )
        .unwrap_err(),
    );
    assert_eq!(
        err,
        "lora-train: training autotune found no plan within the memory budget"
    );

    // 5. First finalist abort -> exact pinned live-limit error.
    let finalists = vec![
        PhaseCFinalist {
            batch: 1,
            ckpt_layers: 8,
            predicted_peak_bytes: 400 * mib(1),
        },
        PhaseCFinalist {
            batch: 2,
            ckpt_layers: 4,
            predicted_peak_bytes: 700 * mib(1),
        },
    ];
    let err = invalid_arg_msg(
        run_phase_c_trials(
            "dpo-train",
            8,
            &finalists,
            &mut live_b,
            Some(budget_bytes),
            || (facts.clone(), base_snap),
            |_, _, _| Err(TrialAbort::LiveLimit("swap spike".into())),
            |_| {},
        )
        .unwrap_err(),
    );
    assert_eq!(
        err,
        "dpo-train: training autotune exceeded the live memory or swap limit (swap spike); pass --checkpoint-every 1 --batch 1 or raise --mem-budget"
    );

    // 6. Second finalist climb-stop -> emits exact warning and retains best completed finalist.
    let mut climb_warnings = Vec::new();
    let outcome = run_phase_c_trials(
        "lora-train",
        8,
        &finalists,
        &mut live_b,
        Some(budget_bytes),
        || (facts.clone(), base_snap),
        |b, _k, _| {
            if b == 1 {
                Ok(TrialStepObservation {
                    elapsed_ms: 10.0,
                    forward_rows: 1000,
                    telemetry: ProbeLiveTelemetry {
                        alloc_step_peak_bytes: 450 * mib(1),
                        ..base_snap
                    },
                })
            } else {
                Ok(TrialStepObservation {
                    elapsed_ms: 10.0,
                    forward_rows: 2000,
                    telemetry: ProbeLiveTelemetry {
                        alloc_step_peak_bytes: 960 * mib(1), // > 95% -> climb stop!
                        ..base_snap
                    },
                })
            }
        },
        |msg| climb_warnings.push(msg.to_string()),
    )
    .unwrap();
    assert_eq!(outcome.winner.batch, 1);
    assert_eq!(outcome.winner.ckpt_layers, 8);
    assert_eq!(climb_warnings.len(), 1);
    assert!(
        climb_warnings[0].starts_with("lora-train: autotune: stopped climb at candidate (batch=2, ckpt=4/8): "),
        "got: {}",
        climb_warnings[0]
    );

    // 7. Deterministic throughput tie-breaking: higher throughput > lower peak > smaller B > smaller N.
    let a = PhaseCTrialResult {
        batch: 2,
        ckpt_layers: 4,
        predicted_peak_bytes: 500,
        measured_step_peak_bytes: 500,
        forward_rows_per_ms: 100.0,
    };
    let b_lower_peak = PhaseCTrialResult {
        measured_step_peak_bytes: 499,
        ..a
    };
    let c_smaller_b = PhaseCTrialResult { batch: 1, ..a };
    let d_smaller_n = PhaseCTrialResult {
        ckpt_layers: 2,
        ..a
    };
    assert!(trial_is_better(&b_lower_peak, &a));
    assert!(trial_is_better(&c_smaller_b, &a));
    assert!(trial_is_better(&d_smaller_n, &a));
}

#[test]
fn profile_atomic_io_and_live_revalidation() {
    // 1. Env dir resolution & unset fallback.
    assert_eq!(resolve_profile_dir_from(None, None), None);
    assert_eq!(
        resolve_profile_dir_from(Some("/tmp/xdg"), Some("/tmp/user_dir")),
        Some(PathBuf::from("/tmp/xdg/rustymetal/profiles"))
    );
    assert_eq!(
        resolve_profile_dir_from(None, Some("/tmp/user_dir")),
        Some(PathBuf::from("/tmp/user_dir/.cache/rustymetal/profiles"))
    );

    // 2. Key determinism and sensitivity.
    let key_base = TrainProfileKeyInputs {
        rustymetal_git_sha: "abc1234".into(),
        trainer: "lora-train".into(),
        loss_and_ref_policy: "sft:mean_ce".into(),
        gpu_device_signature: "M3U;80;84;24A".into(),
        model_arch_fingerprint: "v1:fam=llama:L=4".into(),
        model_header_sample_sha256: "a".repeat(64),
        wsp_patch_digest: None,
        offload_mode: "None".into(),
        map_weight_files: true,
        adapter_and_kernel_flags: "r=8".into(),
        max_seq_len: 512,
        dpo_seq_widths: None,
        dynamic_ntk_cap: None,
        budget_bytes: gib(8),
        pinned_batch: None,
        accum: 1,
        ema_footprint: None,
        riemannion: None,
    };
    let k1 = key_base.compute_hex();
    assert_eq!(k1.len(), 64);
    let mut key_changed = key_base.clone();
    key_changed.accum = 2;
    assert_ne!(k1, key_changed.compute_hex());

    // 3. Atomic write, 0o700 dir + 0o600 file permissions, round-trip read.
    let root = fresh_tmp_dir("atomic-io");
    let cache_dir = root.join("rustymetal").join("profiles");
    let prof = TrainProfileV1 {
        profile_key: k1.clone(),
        num_layers: 4,
        batch: 2,
        ckpt_mask: vec![true, true, false, false],
        measured_static_bytes: mib(100),
        measured_step_peak_bytes: mib(500),
        forward_rows_per_ms: 123.5,
        calibrated_ms: 42,
    };
    let path = write_train_profile_atomic(&cache_dir, &prof).unwrap();
    assert_eq!(path, train_profile_path(&cache_dir, &k1));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir_mode = std::fs::metadata(&cache_dir).unwrap().permissions().mode() & 0o777;
        let file_mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);
    }
    let loaded = read_train_profile(&cache_dir, &k1).unwrap().unwrap();
    assert_eq!(loaded, prof);

    // 4. Pre-commit temp replacement refuses & preserves existing valid bytes.
    let orig_bytes = std::fs::read(&path).unwrap();
    let prof2 = TrainProfileV1 { batch: 3, ..prof.clone() };
    let res = write_train_profile_atomic_with_hook(
        &cache_dir,
        &prof2,
        Some(|tmp_path: &std::path::Path| {
            std::fs::remove_file(tmp_path).unwrap();
            std::fs::write(tmp_path, b"hijacked").unwrap();
            Ok(())
        }),
    );
    assert!(res.is_err(), "replaced temp file must be refused");
    assert_eq!(std::fs::read(&path).unwrap(), orig_bytes);

    // 5. Symlink & 64 KiB cap refusal on read.
    let big_key = "b".repeat(64);
    let big_path = train_profile_path(&cache_dir, &big_key);
    std::fs::write(&big_path, vec![b' '; TRAIN_PROFILE_MAX_BYTES + 1]).unwrap();
    assert!(read_train_profile(&cache_dir, &big_key).is_err());

    #[cfg(unix)]
    {
        let sym_key = "c".repeat(64);
        let sym_path = train_profile_path(&cache_dir, &sym_key);
        std::os::unix::fs::symlink(&path, &sym_path).unwrap();
        assert!(read_train_profile(&cache_dir, &sym_key).is_err());
    }

    // 6. Live headroom revalidation: pass + every invalidation edge.
    let facts = sample_facts(10, 16);
    let snap = ProbeLiveTelemetry {
        alloc_live_bytes: mib(100),
        metal_allocated_bytes: mib(100),
        self_phys_footprint_bytes: Some(mib(100)),
        swap_used_bytes: Some(0),
        alloc_step_peak_bytes: mib(100),
    };
    let budget = ProbeBudget::initialize("lora-train", &facts, snap, Some(mib(1000))).unwrap();
    let det_mask = |count: usize| Ok((0..4).map(|i| i < count).collect::<Vec<_>>());
    assert!(
        revalidate_cached_profile(&prof, &k1, 4, None, &budget, det_mask, |_| true, |_, _| Ok((Level::Pass, None)))
            .is_ok()
    );
    // Key mismatch
    assert!(
        revalidate_cached_profile(&prof, &"0".repeat(64), 4, None, &budget, det_mask, |_| true, |_, _| Ok((Level::Pass, None)))
            .is_err()
    );
    // Layer count mismatch
    assert!(
        revalidate_cached_profile(&prof, &k1, 6, None, &budget, det_mask, |_| true, |_, _| Ok((Level::Pass, None)))
            .is_err()
    );
    // Pinned batch mismatch
    assert!(
        revalidate_cached_profile(&prof, &k1, 4, Some(1), &budget, det_mask, |_| true, |_, _| Ok((Level::Pass, None)))
            .is_err()
    );
    // NTK disallowed
    assert!(
        revalidate_cached_profile(&prof, &k1, 4, None, &budget, det_mask, |_| false, |_, _| Ok((Level::Pass, None)))
            .is_err()
    );
    // Phase B Refuse
    assert!(
        revalidate_cached_profile(&prof, &k1, 4, None, &budget, det_mask, |_| true, |_, _| Ok((Level::Refuse, None)))
            .is_err()
    );
    // Static Metal + cached delta > 95% live budget (delta = 400 MiB; static 600 + 400 = 1000 > 950 MiB)
    let tighter_snap = ProbeLiveTelemetry {
        metal_allocated_bytes: mib(600),
        alloc_live_bytes: mib(600),
        self_phys_footprint_bytes: Some(mib(600)),
        ..snap
    };
    let tighter_b = ProbeBudget::initialize("lora-train", &facts, tighter_snap, Some(mib(1000))).unwrap();
    assert!(
        revalidate_cached_profile(&prof, &k1, 4, None, &tighter_b, det_mask, |_| true, |_, _| Ok((Level::Pass, None)))
            .is_err()
    );

    // 7. Atomic DPO ref metadata helper (`write_atomic_file_checked`) rejects symlink targets.
    let meta_dir = root.join("dpo_meta");
    std::fs::create_dir_all(&meta_dir).unwrap();
    write_atomic_file_checked(&meta_dir, "dpo_ref_meta.json", b"{\"pi_ref\":\"base\"}\n").unwrap();
    assert_eq!(
        std::fs::read_to_string(meta_dir.join("dpo_ref_meta.json")).unwrap(),
        "{\"pi_ref\":\"base\"}\n"
    );
    #[cfg(unix)]
    {
        let sym_meta = meta_dir.join("symlink_meta.json");
        std::os::unix::fs::symlink(meta_dir.join("dpo_ref_meta.json"), &sym_meta).unwrap();
        assert!(write_atomic_file_checked(&meta_dir, "symlink_meta.json", b"{}").is_err());
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn train_probe_guard_restores_state_on_alloc_fault() {
    use crate::lora::{LoraAdapter, LoraConfig, LoraTrainer};
    use crate::nn::{Config, LlamaModel, TrainingCheckpointSchedule, Weights};
    use crate::{Array, Device, Dtype, json};
    use std::collections::HashMap;

    let _lock = crate::alloc::fault::GPU_COUNTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dev = Device::Cpu;
    let (v, d, inter, layers) = (32usize, 16usize, 32usize, 2usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrays.insert(
            name,
            Array::from_slice(&vec![val; n], shape, dev)
                .unwrap()
                .try_astype(Dtype::BF16)
                .unwrap(),
        );
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.1);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.1);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[8], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[8], 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.1);
    }
    put("model.norm.weight".into(), &[d], 1.0);
    put("lm_head.weight".into(), &[v, d], 0.1);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap();
    let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    m.checkpoint_every = 2;
    let tr = LoraTrainer::new(&m, 1e-3, 0.0).unwrap();
    let opt_state = tr.optimizer().state();
    crate::eval(&opt_state).unwrap();
    crate::alloc::clear_cache();

    let res = {
        let mut guard = super::ProbeGuard::enter(&mut m);
        guard
            .set_schedule(TrainingCheckpointSchedule::Mask(vec![true, false]))
            .unwrap();
        crate::alloc::fault::fail_after(4);
        let r = tr.probe_fwd_bwd_step(guard.model(), 1, 4, false);
        crate::alloc::fault::clear();
        r
    };
    assert!(res.is_err(), "injected alloc::fault must fail probe step");
    assert_eq!(m.checkpoint_every, 2, "ProbeGuard Drop must restore checkpoint_every");
    assert_eq!(m.checkpoint_mask, None, "ProbeGuard Drop must restore checkpoint_mask");
    assert_eq!(crate::alloc::cached_bytes(), 0);
}
