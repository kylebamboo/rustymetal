use super::*;
use rustymetal::lora::checkpoint::{ParamManifestEntry, TrainerState, peek_trainer_state_metadata};
use rustymetal::lora::null_basis::NullBasisHeaders;
use rustymetal::lora::train_probe::{detached_null_basis_need, detached_resume_need};
use rustymetal::preflight::{Facts, Level, Need, assess};
use rustymetal::{Array, Error, safetensors};
use std::fs;

fn state(case: &Case) -> TrainerState {
    let (model, trainer) = case.setup(Device::Cpu, TrainingCheckpointSchedule::Interval(1));
    let dir = case.root.join("admission-state");
    trainer
        .save_checkpoint(
            &dir,
            &model,
            &meta(
                &model,
                0,
                SavedTrainPlan::Interval {
                    checkpoint_every: 1,
                },
            ),
        )
        .unwrap();
    peek_trainer_state_metadata(&dir).unwrap()
}

#[test]
fn qwen4_ceiling_includes_nb_basis_and_fold_bytes() {
    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Complement);
    let mut state = state(&case);
    let cfg = config();
    let config_path = case.model.join("config.json");
    fs::write(
        &config_path,
        fixture::MODEL_CONFIG.replace("\"qwen3\"", "\"qwen4exp\",\"partial_rotary_factor\":1.0"),
    )
    .unwrap();
    let headers = NullBasisHeaders::from_hf(&case.model).unwrap();
    let bank = BankSnapshot::open(&case.bank, None, D, 2).unwrap();
    let plan = NullBasisPlan::from_headers(&headers, &cfg, &bank, 0, case.mode).unwrap();
    let facts = Facts {
        cpu: true,
        ..Facts::default()
    };
    let schedule = state.train_plan.as_ref().unwrap().to_schedule();
    let need = |base| {
        detached_null_basis_need(
            &case.model,
            Device::Cpu,
            Some(base),
            false,
            &plan,
            &schedule,
            1,
            16,
            &facts,
        )
    };
    let ceiling = 84u64 << 30;
    let nb_without_base = need(0).unwrap();
    let base_at_equality = ceiling - nb_without_base.total();
    assert_eq!(need(base_at_equality).unwrap().total(), ceiling);
    let err = need(base_at_equality + 1).unwrap_err();
    assert!(
        err.to_string()
            .contains("Qwen4 estimated training peak 84.00 GiB exceeds 84.00 GiB")
    );
    // With the same parameter count and schedule, only the frozen bases and fold scratch differ.
    state.params = vec![ParamManifestEntry {
        name: "sizing-only".into(),
        shape: vec![plan.trainable_elements() as usize],
        dtype: "F32".into(),
        saved_storage_dtype: None,
    }];
    let ordinary =
        detached_resume_need(&case.model, false, &state, 1, false, false, (16, 16)).unwrap();
    assert!(ordinary.total() - ordinary.base_weight_bytes + base_at_equality + 1 < ceiling);
}

const WIDE_DIM: usize = 1024;

fn wide_complement_plan(case: &Case, qwen4: bool) -> (PathBuf, NullBasisPlan) {
    let dir = case.root.join("large-headers");
    fs::create_dir(&dir).unwrap();
    let d = WIDE_DIM;
    let config = r#"{"model_type":"qwen3","hidden_size":1024,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"vocab_size":64,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;
    let config = if qwen4 {
        config.replace("\"qwen3\"", "\"qwen4exp\",\"partial_rotary_factor\":1.0")
    } else {
        config.to_owned()
    };
    fs::write(dir.join("config.json"), config).unwrap();
    let weight = Array::from_slice(&vec![0.0; 256 * d], &[256, d], Device::Cpu).unwrap();
    safetensors::save(
        dir.join("model.safetensors"),
        &[("model.layers.0.self_attn.q_proj.weight", &weight)],
        &[],
    )
    .unwrap();
    let bank = case.root.join("wide-bank.safetensors");
    let mut column = vec![0.0; d];
    column[1] = 1.0;
    let col = Array::from_slice(&column, &[d, 1], Device::Cpu).unwrap();
    safetensors::save(
        &bank,
        &[("subspace.0.layer.0.U", &col)],
        &[
            ("rustymetal.format", "rmx-subspace-bank-v1"),
            ("w0_sha256", &"0".repeat(64)),
            ("hidden_size", "1024"),
            ("hook_point", "trunk_layers"),
            (
                "subspaces",
                r#"[{"id":0,"name":"wide","rank":1,"layers":[0],"ortho_err_f64":0.0}]"#,
            ),
        ],
    )
    .unwrap();
    let bank = BankSnapshot::open(&bank, None, d, 1).unwrap();
    let headers = NullBasisHeaders::from_hf(&dir).unwrap();
    let cfg = LoraConfig {
        r: 1,
        target_modules: LoraConfig::parse_targets("q_proj").unwrap(),
        ..LoraConfig::default()
    };
    let plan = NullBasisPlan::from_headers(&headers, &cfg, &bank, 0, case.mode).unwrap();
    (dir, plan)
}

#[test]
fn fresh_and_resume_budget_include_host_device_installation_overlap() {
    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Complement);
    let mut saved = state(&case);
    let (dir, plan) = wide_complement_plan(&case, false);
    saved.params = vec![ParamManifestEntry {
        name: "sizing-only".into(),
        shape: vec![plan.trainable_elements() as usize],
        dtype: "F32".into(),
        saved_storage_dtype: None,
    }];
    let base = 8 << 20;
    for resume in [
        None,
        Some(SavedTrainPlan::Interval {
            checkpoint_every: 1,
        }),
    ] {
        let schedule = resume.as_ref().map_or(
            TrainingCheckpointSchedule::Interval(0),
            SavedTrainPlan::to_schedule,
        );
        saved.train_plan = resume;
        let mut steady =
            detached_resume_need(&dir, false, &saved, 0, false, false, (1, 1)).unwrap();
        steady.base_weight_bytes = base;
        steady.trainable_state_bytes += plan.basis_bytes();
        steady.activation_bytes += (2 * WIDE_DIM * 4) as u64; // one folded A and its VJP scratch
        let install = base + 2 * plan.basis_bytes() + steady.pool_bytes;
        assert!(steady.total() < install);
        let facts = Facts {
            cpu: true,
            physical_memory: Some(install - 1),
            ..Facts::default()
        };
        assert_ne!(assess(&steady, &facts).level, Level::Refuse);
        let peak = detached_null_basis_need(
            &dir,
            Device::Cpu,
            Some(base),
            false,
            &plan,
            &schedule,
            1,
            1,
            &facts,
        )
        .unwrap();
        assert_eq!(peak.total(), install);
        assert_eq!(assess(&peak, &facts).level, Level::Refuse);
    }
}

#[test]
fn qwen4_installation_ceiling_for_fresh_and_saved_schedules() {
    let _lock = crate::alloc_guard();
    let case = Case::new(NullBasisMode::Complement);
    let mut saved = state(&case);
    let saved_plan = saved.train_plan.take().unwrap();
    let (dir, plan) = wide_complement_plan(&case, true);
    saved.params = vec![ParamManifestEntry {
        name: "sizing-only".into(),
        shape: vec![plan.trainable_elements() as usize],
        dtype: "F32".into(),
        saved_storage_dtype: None,
    }];
    let ceiling = 84u64 << 30;
    let basis_bytes = (WIDE_DIM * (WIDE_DIM - 1) * size_of::<f32>()) as u64;
    let pool_bytes = rustymetal::alloc::max_cached_bytes() as u64;
    let base_at_ceiling = ceiling - 2 * basis_bytes - pool_bytes;
    let facts = Facts {
        cpu: true,
        physical_memory: Some(128u64 << 30),
        ..Facts::default()
    };
    let fresh_interval = 2;
    for (source, train_plan) in [("fresh", None), ("saved", Some(saved_plan))] {
        let schedule = train_plan.as_ref().map_or(
            TrainingCheckpointSchedule::Interval(fresh_interval),
            SavedTrainPlan::to_schedule,
        );
        saved.train_plan = train_plan;
        let mut steady =
            detached_resume_need(&dir, false, &saved, fresh_interval, false, false, (1, 1))
                .unwrap();
        steady.base_weight_bytes = base_at_ceiling + 1;
        steady.trainable_state_bytes += basis_bytes;
        steady.activation_bytes += (2 * WIDE_DIM * size_of::<f32>()) as u64;
        assert!(
            steady.total() < ceiling,
            "{source} training peak must remain below the ceiling at installation + 1 B: {steady:?}"
        );

        let need = |base| {
            detached_null_basis_need(
                &dir,
                Device::Cpu,
                Some(base),
                false,
                &plan,
                &schedule,
                saved.batch,
                1,
                &facts,
            )
        };
        let peak = need(base_at_ceiling).unwrap();
        assert_eq!(
            peak,
            Need {
                base_weight_bytes: base_at_ceiling,
                trainable_state_bytes: basis_bytes,
                activation_bytes: basis_bytes,
                pool_bytes,
            },
            "{source} installation must account for both basis copies and the pool"
        );
        assert_eq!(peak.total(), ceiling, "{source} installation peak");
        assert_eq!(assess(&peak, &facts).level, Level::Pass);

        let err = need(base_at_ceiling + 1).expect_err("Qwen4 installation exceeds 84 GiB by 1 B");
        assert!(
            matches!(&err, Error::Unsupported(message)
                if message == "lora-train: Qwen4 estimated training peak 84.00 GiB exceeds 84.00 GiB"),
            "{source} installation must hit the Qwen4 ceiling: {err:?}"
        );
    }
}
