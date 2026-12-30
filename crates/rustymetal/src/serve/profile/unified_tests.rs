#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::preflight::autotune::KvChoice;
use crate::nn::{Config, LlamaModel, Weights};
use crate::serve::config::{check_models_config_cli_flags, parse_router_config_json};
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TmpDir(PathBuf);

impl TmpDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rmx-unified-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tiny_model(device: Device) -> LlamaModel {
    let config = Config::from_json(&crate::json::parse(
        r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":64,"partial_rotary_factor":1.0,"rope_theta":10000.0,"intermediate_size":128,"vocab_size":64,"rms_norm_eps":1e-6,"tie_word_embeddings":true}"#,
    ).unwrap()).unwrap();
    let mut rng = reference::rng::Rng::new(23);
    let mut weights = HashMap::new();
    let mut add = |name: &str, shape: &[usize], norm: bool| {
        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| if norm { 1.0 } else { rng.uniform(-0.01, 0.01) })
            .collect();
        weights.insert(
            name.to_string(),
            Array::from_slice(&data, shape, device).unwrap().try_astype(crate::Dtype::BF16).unwrap(),
        );
    };
    add("model.embed_tokens.weight", &[64, 64], false);
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        add(&format!("model.layers.0.self_attn.{name}.weight"), &[64, 64], false);
    }
    for name in ["gate_proj", "up_proj"] {
        add(&format!("model.layers.0.mlp.{name}.weight"), &[128, 64], false);
    }
    add("model.layers.0.mlp.down_proj.weight", &[64, 128], false);
    for name in ["input_layernorm", "post_attention_layernorm"] {
        add(&format!("model.layers.0.{name}.weight"), &[64], true);
    }
    add("model.norm.weight", &[64], true);
    let mut model = LlamaModel::from_weights(config, &Weights::from_parts(weights, HashMap::new()), device).unwrap();
    model.exec_mode = if device == Device::Gpu { ExecMode::Fast } else { ExecMode::Exact };
    model
}

fn write_tiny_safetensors_dir(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":64,"partial_rotary_factor":1.0,"rope_theta":10000.0,"intermediate_size":128,"vocab_size":64,"rms_norm_eps":1e-6,"tie_word_embeddings":true}"#,
    ).unwrap();
    let mut rng = reference::rng::Rng::new(29);
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[usize], norm: bool| {
        let data: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|_| if norm { 1.0 } else { rng.uniform(-0.01, 0.01) })
            .collect();
        let arr = Array::from_slice(&data, shape, Device::Cpu).unwrap().try_astype(crate::Dtype::BF16).unwrap();
        tensors.push((name.to_string(), arr));
    };
    add("model.embed_tokens.weight", &[64, 64], false);
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        add(&format!("model.layers.0.self_attn.{name}.weight"), &[64, 64], false);
    }
    for name in ["gate_proj", "up_proj"] {
        add(&format!("model.layers.0.mlp.{name}.weight"), &[128, 64], false);
    }
    add("model.layers.0.mlp.down_proj.weight", &[64, 128], false);
    for name in ["input_layernorm", "post_attention_layernorm"] {
        add(&format!("model.layers.0.{name}.weight"), &[64], true);
    }
    add("model.norm.weight", &[64], true);
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    crate::safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn rich_profile() -> UnifiedProfile {
    UnifiedProfile {
        t1_thresholds: T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT },
        moe_crossover: None,
        serve_knobs: TunedServeKnobs {
            kv_quant: Some(KvChoice::Tq4),
            attn: Some(AttnImpl::Flash),
            slots: Some(4),
            prefill_chunk: Some(512),
            ..Default::default()
        },
        kv_sparse_top_k: Some(2),
        kv_sparse_delta: Some("phase-smooth"),
        kv_probe_mean_kl: Some(0.004),
        calibrated_ms: 42,
    }
}

#[test]
fn serve_unified_profile_applies_cached_knobs_and_honors_explicit_cli_overrides() {
    let profile = rich_profile();
    let mut model = tiny_model(Device::Cpu);
    model.device = Device::Gpu;
    model.exec_mode = ExecMode::Fast;
    model.attn_impl = AttnImpl::Exact;

    // 1. No explicit CLI overrides: cached TQ4, sparse top-k, phase-smooth delta, flash attn, slots=4 apply.
    let mut cfg = ServeConfig::default();
    apply_unified_profile_to_serve(&profile, Path::new("/nonexistent"), &mut model, &mut cfg, ExplicitServeFlags::default());
    assert_eq!(cfg.t1_thresholds, profile.t1_thresholds);
    assert_eq!(cfg.kv_config.quant, Some(KvQuant::SealedTq4));
    let sparse = cfg.kv_config.dyadic_sparse.expect("cached sparse top-k applied");
    assert_eq!(sparse.top_k, 2);
    assert_eq!(sparse.delta_mode(), DyadicDeltaMode::PhaseSmooth);
    assert_eq!(cfg.slots, 4);
    assert_eq!(cfg.prefill_chunk, 512);
    assert_eq!(model.attn_impl, AttnImpl::Flash);

    // 2. Explicit `--kv-quant none`, `--attn exact`, `--slots 3` always win and clear cached sparse.
    model.attn_impl = AttnImpl::Exact;
    let mut pinned = ServeConfig { slots: 3, ..ServeConfig::default() };
    pinned.kv_config.quant = None;
    pinned.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT);
    pinned.explicit_tune_overrides.insert(ExplicitServeOverrides::ATTN);
    pinned.explicit_tune_overrides.insert(ExplicitServeOverrides::SLOTS);
    apply_unified_profile_to_serve(
        &profile,
        Path::new("/nonexistent"),
        &mut model,
        &mut pinned,
        ExplicitServeFlags { kv_quant: true, slots: true, ..Default::default() },
    );
    assert_eq!(pinned.kv_config.quant, None);
    assert_eq!(pinned.kv_config.dyadic_sparse, None);
    assert_eq!(pinned.slots, 3);
    assert_eq!(model.attn_impl, AttnImpl::Exact);

    // 3. Explicit `--kv-sparse-top-k 6` + `--kv-sparse-delta off` override cached top-k=2 & phase-smooth.
    model.attn_impl = AttnImpl::Exact;
    let mut sparse_override = ServeConfig::default();
    sparse_override.kv_config.dyadic_sparse = Some(DyadicSparseConfig::new(6).with_delta_mode(DyadicDeltaMode::Off));
    sparse_override.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_SPARSE_TOP_K);
    sparse_override.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_SPARSE_DELTA);
    apply_unified_profile_to_serve(&profile, Path::new("/nonexistent"), &mut model, &mut sparse_override, ExplicitServeFlags::default());
    assert_eq!(sparse_override.kv_config.quant, Some(KvQuant::SealedTq4));
    let ds = sparse_override.kv_config.dyadic_sparse.unwrap();
    assert_eq!(ds.top_k, 6);
    assert_eq!(ds.delta_mode(), DyadicDeltaMode::Off);

    // 4. Explicit `--kv-quant tq4` + `--kv-sparse-top-k 6` (delta omitted) inherits cached `phase-smooth`.
    let mut delta_inherit = ServeConfig::default();
    delta_inherit.kv_config.quant = Some(KvQuant::Tq4);
    delta_inherit.kv_config.dyadic_sparse = Some(DyadicSparseConfig::new(6));
    delta_inherit.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT);
    delta_inherit.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_SPARSE_TOP_K);
    apply_unified_profile_to_serve(
        &profile,
        Path::new("/nonexistent"),
        &mut model,
        &mut delta_inherit,
        ExplicitServeFlags { kv_quant: true, ..Default::default() },
    );
    assert_eq!(delta_inherit.kv_config.dyadic_sparse.unwrap().delta_mode(), DyadicDeltaMode::PhaseSmooth);

    // 5. Explicit `models-config` `"kv_sparse_top_k": null` keeps sparse disabled.
    let mut sparse_null = ServeConfig::default();
    sparse_null.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_SPARSE_TOP_K);
    apply_unified_profile_to_serve(&profile, Path::new("/nonexistent"), &mut model, &mut sparse_null, ExplicitServeFlags::default());
    assert_eq!(sparse_null.kv_config.dyadic_sparse, None);

    // 6. `--kv-quant auto` clamps to dense `None` when empirical KL probe rejected TQ4 (`kv_quant=F16`, KL present).
    let rejected = UnifiedProfile {
        serve_knobs: TunedServeKnobs { kv_quant: Some(KvChoice::F16), ..Default::default() },
        kv_sparse_top_k: None,
        kv_sparse_delta: None,
        kv_probe_mean_kl: Some(0.08),
        ..rich_profile()
    };
    let mut auto_cfg = ServeConfig::default();
    auto_cfg.kv_config.quant = Some(KvQuant::Auto);
    auto_cfg.explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT);
    apply_unified_profile_to_serve(
        &rejected,
        Path::new("/nonexistent"),
        &mut model,
        &mut auto_cfg,
        ExplicitServeFlags { kv_quant: true, ..Default::default() },
    );
    assert_eq!(auto_cfg.kv_config.quant, None);
}

#[test]
fn generate_and_bench_kv_attn_override_precedence_respects_explicit_flags() {
    let profile = rich_profile();
    let mut model = tiny_model(Device::Cpu);
    model.device = Device::Gpu;
    model.exec_mode = ExecMode::Fast;

    // Default: adopts cached TQ4, sparse top-k=2, phase-smooth, flash.
    let (mut kv, mut attn) = (KvCacheConfig::default(), None);
    apply_unified_profile_to_kv_and_attn(&profile, &model, &mut kv, &mut attn, false, false, false, false, false, false, false);
    assert_eq!(kv.quant, Some(KvQuant::SealedTq4));
    assert_eq!(kv.dyadic_sparse.unwrap().top_k, 2);
    assert_eq!(kv.dyadic_sparse.unwrap().delta_mode(), DyadicDeltaMode::PhaseSmooth);
    assert_eq!(attn, Some(AttnImpl::Flash));

    // Explicit `--kv-quant q8`, `--attn exact` override cached profile and prevent cached sparse.
    let (mut kv2, mut attn2) = (KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }, Some(AttnImpl::Exact));
    apply_unified_profile_to_kv_and_attn(&profile, &model, &mut kv2, &mut attn2, true, false, false, true, false, false, false);
    assert_eq!(kv2.quant, Some(KvQuant::Q8));
    assert_eq!(kv2.dyadic_sparse, None);
    assert_eq!(attn2, Some(AttnImpl::Exact));

    // Explicit `--kv-sparse-top-k 5 --kv-sparse-delta diag` wins over cached top-k=2 / phase-smooth.
    let (mut kv3, mut attn3) = (
        KvCacheConfig {
            dyadic_sparse: Some(DyadicSparseConfig::new(5).with_delta_mode(DyadicDeltaMode::DiagClamped)),
            ..Default::default()
        },
        None,
    );
    apply_unified_profile_to_kv_and_attn(&profile, &model, &mut kv3, &mut attn3, false, true, true, false, false, false, false);
    assert_eq!(kv3.quant, Some(KvQuant::SealedTq4));
    assert_eq!(kv3.dyadic_sparse.unwrap().top_k, 5);
    assert_eq!(kv3.dyadic_sparse.unwrap().delta_mode(), DyadicDeltaMode::DiagClamped);
    assert_eq!(attn3, Some(AttnImpl::Flash));

    // `block_auto_sparse` (e.g. `bench --share`) suppresses cached sparse routing.
    let (mut kv4, mut attn4) = (KvCacheConfig::default(), None);
    apply_unified_profile_to_kv_and_attn(&profile, &model, &mut kv4, &mut attn4, false, false, false, false, false, false, true);
    assert_eq!(kv4.dyadic_sparse, None);
}

#[test]
fn silent_bypass_performs_zero_disk_io_even_with_fifo_sentinel_and_recalibrate() {
    let dir = TmpDir::new("fifo-bypass");
    let fifo = dir.0.join("profiles_fifo");
    let status = std::process::Command::new("/usr/bin/mkfifo").arg(&fifo).status().unwrap();
    assert!(status.success(), "mkfifo failed");
    let model = tiny_model(Device::Cpu);

    for mode in [
        UnifiedProfileMode { exec_mode: ExecMode::Fast, device: Device::Gpu, no_tune_profile: true, recalibrate: true },
        UnifiedProfileMode { exec_mode: ExecMode::Exact, device: Device::Gpu, no_tune_profile: false, recalibrate: true },
        UnifiedProfileMode { exec_mode: ExecMode::Fast, device: Device::Cpu, no_tune_profile: false, recalibrate: true },
    ] {
        let out = resolve_unified_profile_in(
            Some(&fifo),
            Path::new("/nonexistent/checkpoint.gguf"),
            &model,
            None,
            mode,
            CalibrationTrigger::Strict,
        )
        .unwrap();
        assert!(out.is_none(), "bypass must not open FIFO or touch disk: {mode:?}");
    }
}

#[test]
fn models_config_supports_autotune_recalibrate_no_autotune_and_kv_sparse_delta() {
    let parsed = parse_router_config_json(
        r#"{
            "defaults": {
                "no_tune_profile": false,
                "autotune": true,
                "recalibrate": false,
                "kv_quant": "tq4",
                "kv_sparse_top_k": 4,
                "kv_sparse_delta": "off"
            },
            "models": [
                { "alias": "a", "path": "/tmp/a.gguf" },
                { "alias": "b", "path": "/tmp/b.gguf", "recalibrate": true, "kv_sparse_top_k": 8 },
                { "alias": "c", "path": "/tmp/c.gguf", "no_tune_profile": true, "kv_sparse_top_k": null }
            ]
        }"#,
    )
    .unwrap();
    assert!(parsed.models[0].serve.autotune && !parsed.models[0].serve.recalibrate);
    let ds0 = parsed.models[0].serve.kv_config.dyadic_sparse.unwrap();
    assert_eq!(ds0.top_k, 4);
    assert_eq!(ds0.delta_mode(), DyadicDeltaMode::Off);
    assert!(parsed.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_SPARSE_TOP_K));
    assert!(parsed.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_SPARSE_DELTA));

    assert!(parsed.models[1].serve.recalibrate);
    let ds1 = parsed.models[1].serve.kv_config.dyadic_sparse.unwrap();
    assert_eq!(ds1.top_k, 8);
    assert_eq!(ds1.delta_mode(), DyadicDeltaMode::Off);

    assert!(parsed.models[2].serve.no_tune_profile);
    assert_eq!(parsed.models[2].serve.kv_config.dyadic_sparse, None);
    assert!(parsed.models[2].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_SPARSE_TOP_K));
    assert!(!parsed.models[2].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_SPARSE_DELTA));

    // `--kv-sparse-delta` without `kv_sparse_top_k` and invalid delta values fail closed.
    let err_missing = parse_router_config_json(
        r#"{"models":[{"alias":"x","path":"/tmp/x.gguf","kv_sparse_delta":"off"}]}"#,
    )
    .unwrap_err()
    .to_string();
    assert!(err_missing.contains("--kv-sparse-delta requires --kv-sparse-top-k"), "{err_missing}");
    let err_bad = parse_router_config_json(
        r#"{"models":[{"alias":"x","path":"/tmp/x.gguf","kv_quant":"tq4","kv_sparse_top_k":2,"kv_sparse_delta":"bogus"}]}"#,
    )
    .unwrap_err()
    .to_string();
    assert!(err_bad.contains("--kv-sparse-delta: expected off, diag, or phase-smooth"), "{err_bad}");

    // CLI `--models-config` parity diagnostics name every JSON field cleanly.
    let err_cli = check_models_config_cli_flags([
        "--no-autotune", "--autotune", "--recalibrate", "--kv-sparse-delta",
    ])
    .unwrap_err()
    .to_string();
    for needle in [
        "--no-autotune (set \"no_tune_profile\"",
        "--autotune (set \"autotune\"",
        "--recalibrate (set \"recalibrate\"",
        "--kv-sparse-delta (set \"kv_sparse_delta\"",
    ] {
        assert!(err_cli.contains(needle), "missing {needle:?} in {err_cli}");
    }
}

#[cfg(target_os = "macos")]
#[test]
fn fast_gpu_calibrate_hit_and_recalibrate_overwrite_atomically() -> Result<()> {
    let dir = TmpDir::new("gpu-recal");
    let model_dir = dir.0.join("model");
    let profiles_dir = dir.0.join("profiles");
    write_tiny_safetensors_dir(&model_dir);
    let mut model = LlamaModel::load(&model_dir, Device::Gpu)?;
    model.exec_mode = ExecMode::Fast;
    let mode = UnifiedProfileMode {
        exec_mode: ExecMode::Fast,
        device: Device::Gpu,
        no_tune_profile: false,
        recalibrate: false,
    };

    // 1. Default CacheOnly on miss returns None without writing to disk.
    assert!(
        resolve_unified_profile_in(Some(&profiles_dir), &model_dir, &model, None, mode, CalibrationTrigger::CacheOnly)?
            .is_none()
    );
    assert!(!profiles_dir.exists());

    // 2. Strict calibration on miss creates the unified profile atomically and emits `profile: calibrated ...`.
    let (prof1, sum1) = resolve_unified_profile_in(
        Some(&profiles_dir), &model_dir, &model, None, mode, CalibrationTrigger::Strict,
    )?
    .expect("calibration must produce profile");
    let line1 = sum1.format(&prof1);
    assert!(line1.starts_with("profile: calibrated in ") && line1.contains(" ms -> saved "), "{line1}");
    let ProfileSummary::Calibrated { path, .. } = sum1 else { panic!("expected Calibrated") };
    let ino1 = fs::metadata(&path).unwrap().ino();

    // 3. Subsequent CacheOnly call hits the cached profile and emits `profile: hit ...`.
    let (prof2, sum2) = resolve_unified_profile_in(
        Some(&profiles_dir), &model_dir, &model, None, mode, CalibrationTrigger::CacheOnly,
    )?
    .expect("cache hit expected");
    assert_eq!(prof2, prof1);
    assert!(sum2.format(&prof2).starts_with("profile: hit "), "{}", sum2.format(&prof2));
    assert_eq!(fs::metadata(&path).unwrap().ino(), ino1);

    // 4. `--recalibrate` forces a fresh probe and replaces the inode atomically.
    let recal_mode = UnifiedProfileMode { recalibrate: true, ..mode };
    let (prof3, sum3) = resolve_unified_profile_in(
        Some(&profiles_dir), &model_dir, &model, None, recal_mode, CalibrationTrigger::Strict,
    )?
    .expect("recalibrate expected");
    assert!(sum3.format(&prof3).starts_with("profile: calibrated in "), "{}", sum3.format(&prof3));
    let ino3 = fs::metadata(&path).unwrap().ino();
    assert_ne!(ino3, ino1, "atomic tmp+rename must replace inode on --recalibrate");

    // 5. Corrupt profile on CacheOnly is ignored without failing.
    fs::write(&path, "{not-valid-json").unwrap();
    assert!(
        resolve_unified_profile_in(Some(&profiles_dir), &model_dir, &model, None, mode, CalibrationTrigger::CacheOnly)?
            .is_none()
    );
    Ok(())
}
