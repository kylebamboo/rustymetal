//! CLI and models.json boundaries for the one-time KV quantisation policy.

use crate::{MISSING, TmpPath, run_code};
use rustymetal::gguf::Gguf;
use rustymetal::kvcache::{ERR_TQ4_PROTECT_REQUIRES_TQ4, KvCacheConfig, KvQuant};
use rustymetal::offload::cli::resolve_kv_at_load;
use rustymetal::serve::config::{ExplicitServeOverrides, parse_router_config_json};
use rustymetal::{Device, Dtype, Error};

#[path = "../support/swa_ring_fixture.rs"]
mod swa_ring_fixture;

#[test]
fn serve_and_generate_reject_bad_load_policy_flags_before_opening_model() {
    for prefix in [
        &["serve", "-m", MISSING][..],
        &["generate", MISSING, "prompt"][..],
    ] {
        for (flags, expected) in [
            (&["--kv-load=auto"][..], "unknown flag --kv-load"),
            (&["--kv-quant", "f16"][..], "use \"none\""),
            (
                &["--kv-quant=sealed"][..],
                "expected auto, none, q8, q4, tq4",
            ),
            (
                &["--kv-quant=auto", "--no-kv-tq4-protect-boundaries"][..],
                ERR_TQ4_PROTECT_REQUIRES_TQ4,
            ),
            (
                &["--kv-quant=tq-k3v2", "--kv-tq4-protect-boundaries"][..],
                ERR_TQ4_PROTECT_REQUIRES_TQ4,
            ),
        ] {
            let args = [prefix, flags].concat();
            let (code, _, stderr) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {stderr}");
            assert!(stderr.contains(expected), "{args:?}: {stderr}");
        }
    }
}

#[test]
fn serve_models_config_rejects_cli_override_and_validates_effective_policy() {
    let cfg = TmpPath::new("serve-kv-load-policy", "models.json");
    // Use an invalid file so the dedicated override refusal demonstrably wins.
    std::fs::write(&cfg, "{").unwrap();
    let (code, _, stderr) = run_code(&[
        "serve",
        "--models-config",
        cfg.to_str().unwrap(),
        "--kv-quant=auto",
    ]);
    assert_eq!(code, Some(1), "{stderr}");
    assert!(
        stderr.contains(r#"refusing --kv-quant (set \"kv_quant\""#),
        "{stderr}"
    );

    for (defaults, model, expected) in [
        (r#""kv_quant":true"#, "", "\"kv_quant\" must be a string"),
        (
            r#""kv_quant":"k4v2""#,
            "",
            "expected auto, none, q8, q4, tq4",
        ),
        (
            r#""kv_dtype":"f32""#,
            r#","kv_quant":"tq-k3v2""#,
            "sealed KV requires --kv-dtype",
        ),
        (
            r#""kv_quant":"auto""#,
            r#","kv_tq4_protect_boundaries":false"#,
            ERR_TQ4_PROTECT_REQUIRES_TQ4,
        ),
    ] {
        let json =
            format!(r#"{{"defaults":{{{defaults}}},"models":[{{"path":"model.gguf"{model}}}]}}"#);
        let result = parse_router_config_json(&json);
        assert!(
            matches!(result, Err(Error::InvalidArgument(ref msg)) if msg.contains(expected)),
            "{json}: {result:?}"
        );
    }

    let loaded = parse_router_config_json(r#"{
        "defaults":{"kv_quant":"auto","kv_dtype":"f32"},
        "models":[{"path":"auto.gguf"},{"path":"compact.gguf","kv_quant":"tq-k4v2","kv_dtype":"f16"}]
    }"#).unwrap();
    for (entry, quant, dtype) in [
        (&loaded.models[0], KvQuant::Auto, Dtype::F32),
        (&loaded.models[1], KvQuant::TqK4V2, Dtype::F16),
    ] {
        let cfg = &entry.serve;
        assert_eq!(
            (cfg.kv_config.quant, cfg.kv_config.store_dtype),
            (Some(quant), Some(dtype))
        );
        assert!(
            cfg.explicit_tune_overrides
                .contains(ExplicitServeOverrides::KV_QUANT)
        );
    }
}

#[test]
fn load_time_policy_resolves_auto_and_respects_explicit_dense_and_legacy_choices() {
    let path = TmpPath::new("kv-load-model", "model.gguf");
    swa_ring_fixture::write_gemma4_ring_fixture_window(&path, true, 4);
    let model = Gguf::open(&path, Device::Cpu)
        .unwrap()
        .load_model()
        .unwrap();
    let resolve = |cfg, slots| {
        resolve_kv_at_load("test", &model, cfg, Some(&path), 4096, slots, false).unwrap()
    };

    let auto = KvCacheConfig {
        quant: Some(KvQuant::Auto),
        ..Default::default()
    };
    assert!(
        matches!(model.new_cache_with(auto), Err(Error::InvalidArgument(ref msg))
        if msg.contains("must be resolved before allocating a cache"))
    );
    assert_eq!(resolve(auto, 1).quant, Some(KvQuant::TqK4V2));
    assert_eq!(resolve(auto, 0).quant, None);
    let f32 = KvCacheConfig {
        store_dtype: Some(Dtype::F32),
        ..auto
    };
    let resolved = resolve(f32, 1);
    assert_eq!(
        (resolved.quant, resolved.store_dtype),
        (None, Some(Dtype::F32))
    );
    assert_eq!(model.new_cache_with(resolved).unwrap().config().quant, None);

    for (request, expected) in [
        (None, None),
        (Some(KvQuant::Tq4), Some(KvQuant::SealedTq4)),
        (Some(KvQuant::TqK8V4), Some(KvQuant::TqK8V4)),
        (Some(KvQuant::TqK3V2), Some(KvQuant::TqK3V2)),
    ] {
        assert_eq!(
            resolve(
                KvCacheConfig {
                    quant: request,
                    ..auto
                },
                1
            )
            .quant,
            expected
        );
    }
}
