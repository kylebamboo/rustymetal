use super::{TUNE_EXACT_REFUSAL, parse_args};
use rustymetal::preflight::Facts;
use std::path::Path;

#[test]
fn tune_bypass_aliases_skip_profile_resolution_even_when_recalibrating() {
    for flag in ["--no-tune-profile", "--no-autotune"] {
        let args = [flag.into(), "--recalibrate".into()];
        let cfg = parse_args(&args).unwrap_or_else(|e| panic!("bypass and refresh flags: {e}"));
        assert!(cfg.no_tune_profile && cfg.recalibrate && !cfg.legacy_search);
        super::calibration::calibrate_profile(
            &cfg,
            Path::new("missing-checkpoint.gguf"),
            &Facts::default(),
        )
        .unwrap_or_else(|e| panic!("bypass before filesystem access: {e}"));
    }
    for flag in ["--exact", "--t2", "--cpu"] {
        assert_eq!(
            parse_args(&[flag.into(), "--recalibrate".into()])
                .err()
                .unwrap_or_else(|| panic!("fixed schedule")),
            TUNE_EXACT_REFUSAL
        );
    }
}

#[test]
fn tune_refresh_flags_and_legacy_output_parse() {
    assert!(
        parse_args(&["--recalibrate".into()])
            .unwrap_or_else(|e| panic!("refresh flag: {e}"))
            .recalibrate
    );
    assert!(
        parse_args(&["--out".into(), "legacy.json".into()])
            .unwrap_or_else(|e| panic!("legacy output: {e}"))
            .legacy_search
    );
    assert_eq!(
        parse_args(&["--recalibrate".into(), "--out=legacy.json".into()])
            .err()
            .unwrap_or_else(|| panic!("legacy output conflicts with forced refresh")),
        super::RECALIBRATE_LEGACY_REFUSAL,
    );
    for flag in ["--recalibrate=false", "--no-autotune=false"] {
        assert_eq!(
            parse_args(&[flag.into()])
                .err()
                .unwrap_or_else(|| panic!("boolean value must be omitted")),
            super::USAGE
        );
    }
}

use super::calibration::sparse_probe_eligible;
use rustymetal::kvcache::topology::{
    KvLayerTopology, KvModelTopology, KvPlaneCoupling, KvSpanKind,
};

#[test]
fn sparse_probe_checks_independent_global_topology_and_trained_indexers() {
    let eligible = KvLayerTopology {
        span: KvSpanKind::FullGlobal,
        coupling: KvPlaneCoupling::IndependentKV,
        has_trained_indexer: false,
        has_qk_norm: false,
        h_kv: 8,
        head_dim: 64,
        rotary_dim: 64,
    };
    let shared = KvLayerTopology {
        coupling: KvPlaneCoupling::SharedKeQV,
        ..eligible
    };
    let indexed = KvLayerTopology {
        has_trained_indexer: true,
        ..eligible
    };
    let local = KvLayerTopology {
        span: KvSpanKind::SlidingWindow(128),
        ..eligible
    };
    assert!(sparse_probe_eligible(&KvModelTopology::from_layers(vec![
        eligible, local
    ])));
    for unsupported in [shared, indexed] {
        assert!(!sparse_probe_eligible(&KvModelTopology::from_layers(vec![
            eligible,
            unsupported
        ])));
    }
    assert!(!sparse_probe_eligible(&KvModelTopology::from_layers(vec![
        local
    ])));
}

#[cfg(target_os = "macos")]
#[test]
fn fast_gpu_calibration_exercises_real_sealed_and_phase_smooth_decode() -> rustymetal::Result<()> {
    use super::calibration::LiveCalibrationModel;
    use rustymetal::nn::{Config, LlamaModel, Weights};
    use rustymetal::preflight::autotune::{
        KvChoice, UnifiedProfileMode, calibrate::calibrate_checkpoint,
    };
    use rustymetal::{
        Array, Device, Dtype, ExecMode, T1Thresholds, T1ThresholdsGuard, active_t1_thresholds,
    };
    use std::collections::HashMap;

    let config = Config::from_json(&rustymetal::json::parse(
        r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":64,"partial_rotary_factor":1.0,"rope_theta":10000.0,"intermediate_size":128,"vocab_size":64,"rms_norm_eps":1e-6,"tie_word_embeddings":true}"#,
    )?)?;
    let mut rng = reference::rng::Rng::new(19);
    let mut weights = HashMap::new();
    let mut add = |name: &str, shape: &[usize], norm: bool| -> rustymetal::Result<()> {
        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| if norm { 1.0 } else { rng.uniform(-0.01, 0.01) })
            .collect();
        weights.insert(
            name.to_string(),
            Array::from_slice(&data, shape, Device::Gpu)?.try_astype(Dtype::BF16)?,
        );
        Ok(())
    };
    add("model.embed_tokens.weight", &[64, 64], false)?;
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        add(
            &format!("model.layers.0.self_attn.{name}.weight"),
            &[64, 64],
            false,
        )?;
    }
    for name in ["gate_proj", "up_proj"] {
        add(
            &format!("model.layers.0.mlp.{name}.weight"),
            &[128, 64],
            false,
        )?;
    }
    add("model.layers.0.mlp.down_proj.weight", &[64, 128], false)?;
    for name in ["input_layernorm", "post_attention_layernorm"] {
        add(&format!("model.layers.0.{name}.weight"), &[64], true)?;
    }
    add("model.norm.weight", &[64], true)?;
    let mut model = LlamaModel::from_weights(
        config,
        &Weights::from_parts(weights, HashMap::new()),
        Device::Gpu,
    )?;
    model.exec_mode = ExecMode::Fast;
    let model = LiveCalibrationModel::new(&model);
    let mode = UnifiedProfileMode {
        exec_mode: ExecMode::Fast,
        device: Device::Gpu,
        no_tune_profile: false,
        recalibrate: false,
    };
    let prior = T1Thresholds {
        t1_gemm_min_m: 15,
        ..T1Thresholds::DEFAULT
    };
    let _outer = T1ThresholdsGuard::new(prior)?;
    assert!(
        calibrate_checkpoint(
            UnifiedProfileMode {
                exec_mode: ExecMode::Exact,
                ..mode
            },
            &model,
            &[]
        )?
        .is_none()
    );
    assert!(
        calibrate_checkpoint(
            UnifiedProfileMode {
                no_tune_profile: true,
                ..mode
            },
            &model,
            &[]
        )?
        .is_none()
    );
    assert!(
        calibrate_checkpoint(
            UnifiedProfileMode {
                device: Device::Cpu,
                ..mode
            },
            &model,
            &[]
        )?
        .is_none()
    );
    let profile = calibrate_checkpoint(mode, &model, &[1, 5, 11, 3, 7])?
        .unwrap_or_else(|| panic!("missing GPU calibration"));
    assert_eq!(active_t1_thresholds(), prior);
    profile.t1_thresholds.validate()?;
    assert_eq!(profile.serve_knobs.kv_quant, Some(KvChoice::Tq4));
    assert_eq!(profile.kv_sparse_delta, Some("phase-smooth"));
    assert!(
        profile
            .kv_probe_mean_kl
            .is_some_and(|kl| (0.0..=0.025).contains(&kl))
    );
    Ok(())
}
