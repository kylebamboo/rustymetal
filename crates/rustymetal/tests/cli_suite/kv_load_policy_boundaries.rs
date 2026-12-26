//! CLI and models.json boundaries for the one-time KV quantisation policy.

use crate::{MISSING, TmpPath, run_code};
use rustymetal::gguf::Gguf;
use rustymetal::kvcache::{ERR_TQ4_PROTECT_REQUIRES_TQ4, KvCacheConfig, KvQuant, PagedKvPool};
use rustymetal::offload::cli::{resolve_kv_at_load, resolve_kv_at_load_for_paged};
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

#[test]
fn sparse_kv_models_config_merges_defaults_and_explicit_null() {
    let loaded = parse_router_config_json(r#"{
        "defaults":{"kv_quant":"tq4","kv_sparse_top_k":8},
        "models":[
            {"path":"inherited.gguf"},
            {"path":"overridden.gguf","kv_quant":"tq-k4v2","kv_sparse_top_k":16},
            {"path":"cleared.gguf","kv_quant":"none","kv_sparse_top_k":null,"cpu":true}
        ]
    }"#).unwrap();
    for (entry, top_k) in loaded.models.iter().zip([Some(8), Some(16), None]) {
        assert_eq!(entry.serve.kv_config.dyadic_sparse.map(|s| s.top_k), top_k);
        assert!(entry.serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT));
    }
    let loaded = parse_router_config_json(r#"{
        "models":[{"path":"default.gguf"},{"path":"explicit.gguf","kv_sparse_top_k":null}]
    }"#).unwrap();
    assert!(!loaded.models[0].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT));
    assert!(loaded.models[1].serve.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT));
}

#[test]
fn sparse_kv_models_config_refuses_invalid_effective_policy_before_loading() {
    let cfg = TmpPath::new("serve-sparse-kv-policy", "models.json");
    for (fields, expected) in [
        (r#""kv_sparse_top_k":0"#, "--kv-sparse-top-k must be >= 1"),
        (r#""kv_sparse_top_k":-1"#, "--kv-sparse-top-k must be >= 1"),
        (r#""kv_sparse_top_k":1.5"#, "--kv-sparse-top-k must be >= 1"),
        (r#""kv_sparse_top_k":true"#, "--kv-sparse-top-k must be >= 1"),
        (r#""kv_sparse_top_k":18446744073709551616"#, "--kv-sparse-top-k must be >= 1"),
        (r#""kv_sparse_top_k":8,"kv_quant":"q8""#, "--kv-sparse-top-k requires --kv-quant tq4, tq-k4v2, or tq-k3v2"),
        (r#""kv_sparse_top_k":8,"exact":true"#, "--kv-sparse-top-k cannot be combined with --exact, --t2, or --cpu"),
        (r#""kv_sparse_top_k":8,"cpu":true"#, "--kv-sparse-top-k cannot be combined with --exact, --t2, or --cpu"),
        (r#""kv_sparse_top_k":8,"embeddings":true"#, "--embeddings cannot be combined with --kv-sparse-top-k"),
        (r#""kv_sparse_top_k":8,"kv_dtype":"f32""#, "sealed KV requires --kv-dtype bf16, f16 or default"),
        (r#""kv_sparse_top_k":8,"kv_quant":"tq-k3v2","kv_tq4_protect_boundaries":false"#,
            "--[no-]kv-tq4-protect-boundaries cannot be combined with --kv-sparse-top-k"),
        (r#""kv_sparse_top_k":8,"kv_window":256"#, "kv_tq4: sliding-window (--kv-window), per-layer SWA, and --context-shift are not supported in Slice 1"),
    ] {
        let json = format!(r#"{{"defaults":{{"kv_quant":"tq4"}},"models":[{{"path":"{MISSING}",{fields}}}]}}"#);
        std::fs::write(&cfg, json).unwrap();
        let (code, _, err) = run_code(&["serve", "--models-config", cfg.to_str().unwrap()]);
        assert_eq!(code, Some(2), "{fields}: {err}");
        assert!(err.lines().any(|line| line == expected), "{fields}: {err}");
    }
    let (code, _, err) = run_code(&["serve", "--models-config", cfg.to_str().unwrap(), "--kv-sparse-top-k=8"]);
    assert_eq!(code, Some(1), "{err}");
    assert!(err.contains(r#"refusing --kv-sparse-top-k (set \"kv_sparse_top_k\""#), "{err}");
}

#[test]
fn sparse_kv_load_preserves_budget_and_refuses_models_without_sealed_kv() {
    let path = TmpPath::new("sparse-kv-load-model", "model.gguf");
    swa_ring_fixture::write_gemma4_ring_fixture_window(&path, true, 4);
    let mut model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let cfg = KvCacheConfig {
        quant: Some(KvQuant::Tq4),
        dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(8)),
        ..Default::default()
    };
    let resolved = resolve_kv_at_load("test", &model, cfg, None, 4096, 1, false).unwrap();
    assert_eq!(resolved.quant, Some(KvQuant::SealedTq4));
    assert_eq!(resolved.dyadic_sparse, cfg.dyadic_sparse);
    assert_eq!(resolved.for_draft().dyadic_sparse, None);

    model.config.sliding_window = Some(256);
    let err = resolve_kv_at_load("test", &model, cfg, None, 4096, 1, false).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref msg) if msg == "--kv-sparse-top-k requires a model supporting sealed KV"));
}

#[test]
fn single_model_serve_validates_sparse_mla_geometry_after_legacy_bypass() {
    use crate::gguf_writer::{Md, T, build, strs};
    use rustymetal::gguf::GgmlType;

    let path = TmpPath::new("sparse-kv-serve-mla", "model.gguf");
    let tokens: Vec<String> = (0..16).map(|i| format!("t{i}")).collect();
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let metadata = [
        ("general.architecture", Md::Str("deepseek2".into())),
        ("deepseek2.block_count", Md::U32(1)),
        ("deepseek2.embedding_length", Md::U32(64)),
        ("deepseek2.feed_forward_length", Md::U32(64)),
        ("deepseek2.expert_count", Md::U32(2)),
        ("deepseek2.expert_used_count", Md::U32(1)),
        ("deepseek2.attention.head_count", Md::U32(1)),
        ("deepseek2.attention.head_count_kv", Md::U32(1)),
        ("deepseek2.attention.key_length", Md::U32(64)),
        ("deepseek2.attention.value_length", Md::U32(32)),
        ("deepseek2.attention.kv_lora_rank", Md::U32(16)),
        ("deepseek2.attention.layer_norm_rms_epsilon", Md::F32(1e-6)),
        ("deepseek2.rope.dimension_count", Md::U32(32)),
        ("tokenizer.ggml.model", Md::Str("gpt2".into())),
        ("tokenizer.ggml.pre", Md::Str("llama-bpe".into())),
        ("tokenizer.ggml.tokens", strs(&tokens)),
        ("tokenizer.ggml.merges", strs(&[])),
    ];
    let tensors = [
        ("token_embd.weight", &[64, 16][..]),
        ("output_norm.weight", &[64]),
        ("blk.0.attn_norm.weight", &[64]),
        ("blk.0.attn_q.weight", &[64, 64]),
        ("blk.0.attn_kv_a_mqa.weight", &[64, 48]),
        ("blk.0.attn_kv_a_norm.weight", &[16]),
        ("blk.0.attn_kv_b.weight", &[16, 64]),
        ("blk.0.attn_output.weight", &[32, 64]),
        ("blk.0.ffn_norm.weight", &[64]),
        ("blk.0.ffn_gate.weight", &[64, 64]),
        ("blk.0.ffn_up.weight", &[64, 64]),
        ("blk.0.ffn_down.weight", &[64, 64]),
    ].map(|(name, dims)| T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: dims.to_vec(),
        data: vec![0; dims.iter().product::<u64>() as usize * 4],
    });
    std::fs::write(&path, build(&metadata, &tensors, 32)).unwrap();

    for (quant, expected, bypassed) in [
        ("none", "dyadic sparse MLA requires a 512+64 latent cache", false),
        ("tq4", "dyadic sparse MLA requires a 512+64 latent cache", true),
        ("tq-k8v4", "dyadic sparse MLA requires a 512+64 latent cache", true),
        ("tq-k4v2", "mla_append: sliding-window and quantized MLA latent caches are not yet supported", false),
        ("tq-k3v2", "mla_append: sliding-window and quantized MLA latent caches are not yet supported", false),
    ] {
        let (code, _, err) = run_code(&[
            "serve", "-m", path.to_str().unwrap(), "--port", "0", "--no-tune-profile",
            "--kv-quant", quant, "--kv-sparse-top-k", "8",
        ]);
        assert_eq!(code, Some(1), "{quant}: {err}");
        assert!(err.contains(expected), "{quant}: {err}");
        assert_eq!(err.contains("bypassed on compressed MLA latent cache"), bypassed, "{quant}: {err}");
    }
}

#[test]
fn paged_kv_keeps_legacy_tq4() {
    use rustymetal::nn::{Config, LlamaModel, Weights};
    use rustymetal::Array;
    use std::collections::HashMap;

    // Build an ArchId::Standard uniform-GQA BF16 model with head_dim=64 (both supports_sealed
    // and PagedKvPool::for_model eligible).
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 2usize, 2usize, 64usize, 64usize, 32usize, 3usize);
    let cfg_json = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":10000.0,"tie_word_embeddings":false}}"#
    );
    let config = Config::from_json(&rustymetal::json::parse(&cfg_json).unwrap()).unwrap();
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize]| {
        let n: usize = shape.iter().product();
        wts.insert(
            name,
            Array::from_slice(&vec![0.01f32; n], shape, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
        );
    };
    add("model.embed_tokens.weight".into(), &[vocab, d]);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k]);
        }
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d]);
        add(format!("{p}.mlp.up_proj.weight"), &[f, d]);
        add(format!("{p}.mlp.down_proj.weight"), &[d, f]);
        add(format!("{p}.input_layernorm.weight"), &[d]);
        add(format!("{p}.post_attention_layernorm.weight"), &[d]);
    }
    add("model.norm.weight".into(), &[d]);
    add("lm_head.weight".into(), &[vocab, d]);
    let model = LlamaModel::from_weights(config, &Weights::from_arrays(wts), Device::Cpu).unwrap();

    // Control: without paged_kv, Tq4 upgrades to SealedTq4 on Standard uniform-GQA models.
    let tq4_default = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() };
    let non_paged = resolve_kv_at_load("test", &model, tq4_default, None, 4096, 1, false).unwrap();
    assert_eq!(non_paged.quant, Some(KvQuant::SealedTq4));

    // With paged_kv = true, Tq4 bypasses SealedTq4 upgrade and honors --[no-]kv-tq4-protect-boundaries.
    for protect in [true, false] {
        let cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: protect, ..Default::default() };
        let resolved = resolve_kv_at_load_for_paged("test", &model, cfg, None, 4096, 1, true, true).unwrap();
        assert_eq!(resolved.quant, Some(KvQuant::Tq4));
        assert_eq!(resolved.tq4_protect_boundaries, protect);
        // Resolved config is accepted by PagedKvPool::for_model (does not hit ERR_SEALED_PAGED).
        let pool = PagedKvPool::for_model(&model, 4, 256, &resolved).unwrap();
        assert_eq!(pool.quant(), Some(KvQuant::Tq4));
    }

    // TqK8V4 and None are preserved under paged_kv = true.
    for q in [None, Some(KvQuant::TqK8V4)] {
        let cfg = KvCacheConfig { quant: q, tq4_protect_boundaries: false, ..Default::default() };
        let resolved = resolve_kv_at_load_for_paged("test", &model, cfg, None, 4096, 1, q.is_some(), true).unwrap();
        assert_eq!(resolved.quant, q);
        assert!(!resolved.tq4_protect_boundaries);
    }

    // Unsupported quant modes fail closed with the pinned paged-kv string.
    for bad in [KvQuant::Auto, KvQuant::Q8, KvQuant::Q4] {
        let cfg = KvCacheConfig { quant: Some(bad), ..Default::default() };
        let err = resolve_kv_at_load_for_paged("test", &model, cfg, None, 4096, 1, false, true).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref m) if m == "--paged-kv supports only --kv-quant none, tq4, tq-k8v4, tq-k4v2, or tq-k3v2"),
            "{bad:?}: {err:?}"
        );
    }
    for quant in [KvQuant::TqK4V2, KvQuant::TqK3V2, KvQuant::SealedTq4] {
        let cfg = KvCacheConfig { quant: Some(quant), ..Default::default() };
        let err = resolve_kv_at_load_for_paged("test", &model, cfg, None, 4096, 1, false, true).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(ref m)
            if m == "--paged-kv with sealed KV quantization requires --fast on GPU"), "{err:?}");
    }

    // --kv-sparse-top-k fails closed under paged_kv = true.
    let sparse = KvCacheConfig {
        quant: Some(KvQuant::Tq4),
        dyadic_sparse: Some(rustymetal::kvcache::DyadicSparseConfig::new(8)),
        ..Default::default()
    };
    let err = resolve_kv_at_load_for_paged("test", &model, sparse, None, 4096, 1, false, true).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "--paged-kv with --kv-sparse-top-k requires --fast on GPU"),
        "{err:?}"
    );
}

#[test]
fn sparse_kv_rejects_unquantised_window_before_opening_model() {
    const MESSAGE: &str = "--kv-sparse-top-k cannot be combined with --kv-window";
    for prefix in [&["serve", "-m", MISSING][..], &["generate", MISSING, "prompt"][..]] {
        for quant in [&[][..], &["--kv-quant=none"][..]] {
            let args = [prefix, &["--kv-sparse-top-k=8", "--kv-window=256"], quant].concat();
            let (code, _, err) = run_code(&args);
            assert_eq!(code, Some(2), "{args:?}: {err}");
            assert!(err.lines().any(|line| line == MESSAGE), "{args:?}: {err}");
        }
    }

    let cfg = TmpPath::new("serve-sparse-unquantised-window", "models.json");
    for quant in ["", r#","kv_quant":"none""#] {
        let json = format!(
            r#"{{"defaults":{{"kv_sparse_top_k":8{quant}}},"models":[{{"path":"{MISSING}","kv_window":256}}]}}"#
        );
        std::fs::write(&cfg, &json).unwrap();
        let (code, _, err) = run_code(&["serve", "--models-config", cfg.to_str().unwrap()]);
        assert_eq!(code, Some(2), "{json}: {err}");
        assert!(err.lines().any(|line| line == MESSAGE), "{json}: {err}");
    }
}

#[test]
fn sparse_kv_help_describes_mla_head_tiles() {
    for command in ["serve", "generate", "bench", "long-context"] {
        let (code, out, err) = run_code(&[command, "--help"]);
        assert_eq!(code, Some(0), "{command}: {err}");
        assert!(
            out.lines().chain(err.lines()).any(|line| line.contains("--kv-sparse-top-k") && line.contains("MLA head tile")),
            "{command}: {out}{err}"
        );
    }
}
