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
    // Narrow global KV bottleneck (1 global head, 64 dims) keeps `--kv-quant auto` conservative
    // (`SealedTq4` instead of aggressive `TqK4V2`/`TqK3V2` V2b auto-downgrade).
    assert_eq!(resolve(auto, 1).quant, Some(KvQuant::SealedTq4));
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

#[test]
fn topology_kv_policy_and_attn_auto_and_two_pass_slots() {
    use rustymetal::kvcache::{GlobalKvBudget, KvModelTopology, KvPlaneCoupling, KvSpanKind};
    use rustymetal::nn::{Config, LlamaModel, Weights};
    use rustymetal::offload::cli::resolve_kv_at_load_with_notice;
    use rustymetal::serve::profile::resolve_attn_for_model;
    use rustymetal::{Array, AttnImpl, ExecMode};
    use std::collections::HashMap;

    // 1. Wide IndependentKV GQA (>12 global KV heads and >4096 global KV dims):
    //    `--kv-quant auto` under bandwidth/memory pressure resolves to `TqK4V2`, and
    //    `resolve_attn_for_model` resolves `None -> Flash` in Fast vs `Exact` in Exact.
    let (d, h, hkv, hd, f, vocab, layers) = (64usize, 4usize, 4usize, 256usize, 64usize, 32usize, 5usize);
    // 5 layers * 4 kv_heads = 20 global heads (> 12); 20 * 256 = 5120 global dims (> 4096).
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
    let wide = LlamaModel::from_weights(config, &Weights::from_arrays(wts), Device::Cpu).unwrap();

    let topo = KvModelTopology::from_model(&wide);
    assert_eq!(topo.budget, GlobalKvBudget { global_kv_layers: 5, global_kv_heads: 20, global_kv_dims: 5120 });
    assert!(!topo.budget.is_narrow_bottleneck());
    assert!(topo.allows_v2b());
    let auto = KvCacheConfig { quant: Some(KvQuant::Auto), ..Default::default() };
    let (res1, notice1) = resolve_kv_at_load_with_notice("serve", &wide, auto, None, 4096, 1, false).unwrap();
    assert_eq!(res1.quant, Some(KvQuant::TqK4V2));
    assert!(notice1.as_deref().is_some_and(|s| s.contains("slots=1") && s.contains("tq-k4v2")));

    // AttnImpl auto resolution: Fast -> Flash, Exact -> Exact, explicit overrides preserved.
    let kv_dense = KvCacheConfig::default();
    assert_eq!(resolve_attn_for_model(None, ExecMode::Fast, &wide, &kv_dense), AttnImpl::Flash);
    assert_eq!(resolve_attn_for_model(None, ExecMode::Exact, &wide, &kv_dense), AttnImpl::Exact);
    assert_eq!(resolve_attn_for_model(Some(AttnImpl::Exact), ExecMode::Fast, &wide, &kv_dense), AttnImpl::Exact);
    assert_eq!(resolve_attn_for_model(Some(AttnImpl::Flash), ExecMode::Exact, &wide, &kv_dense), AttnImpl::Flash);

    // 2. SharedKeQV global layer blocks V2b structurally (both explicit and `--kv-quant auto`).
    let path = TmpPath::new("kv-load-shared-keqv", "model.gguf");
    swa_ring_fixture::write_gemma4_ring_fixture_window(&path, true, 4);
    let mut shared = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    for l in &mut shared.gemma4.as_mut().unwrap().layers {
        l.has_v_proj = false;
    }
    let st = KvModelTopology::from_model(&shared);
    assert_eq!(st.layers[0].span, KvSpanKind::SlidingWindow(4));
    assert_eq!(st.layers[1].span, KvSpanKind::FullGlobal);
    assert_eq!(st.layers[1].coupling, KvPlaneCoupling::SharedKeQV);
    assert!(!st.allows_v2b());
    assert_eq!(resolve_kv_at_load("test", &shared, auto, Some(&path), 4096, 1, false).unwrap().quant, Some(KvQuant::SealedTq4));
    for v2b in [KvQuant::TqK4V2, KvQuant::TqK3V2] {
        let err = resolve_kv_at_load("test", &shared, KvCacheConfig { quant: Some(v2b), ..Default::default() }, Some(&path), 4096, 1, false).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref m) if m.contains("share K=V planes")), "{v2b:?}: {err:?}");
    }

    // 3. LatentMla topology blocks V2b structurally (explicit refusal, `--kv-quant auto` -> None).
    let mla_path = TmpPath::new("kv-load-mla-topo", "model.gguf");
    {
        use crate::gguf_writer::{Md, T, build, strs};
        use rustymetal::gguf::GgmlType;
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
        std::fs::write(&mla_path, build(&metadata, &tensors, 32)).unwrap();
    }
    let mla = Gguf::open(&mla_path, Device::Cpu).unwrap().load_model().unwrap();
    let mla_topo = KvModelTopology::from_model(&mla);
    assert!(mla_topo.has_latent_mla());
    assert!(!mla_topo.allows_v2b());
    assert_eq!(resolve_kv_at_load("test", &mla, auto, Some(&mla_path), 4096, 1, false).unwrap().quant, None);
    for v2b in [KvQuant::TqK4V2, KvQuant::TqK3V2] {
        let err = resolve_kv_at_load("test", &mla, KvCacheConfig { quant: Some(v2b), ..Default::default() }, Some(&mla_path), 4096, 1, false).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref m) if m.contains("compressed MLA latent")), "{v2b:?}: {err:?}");
    }
}

#[test]
fn serve_slots_auto_with_kv_quant_auto_logs_once_and_clamps_to_max_auto_slots() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let root = TmpPath::dir("serve-slots-auto-kv-auto", "run");
    let model_dir = root.join("model");
    crate::write_tiny_model(&model_dir);
    let log = root.join("serve.log");
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args([
            "serve", "--host", "127.0.0.1", "--port", "0", "--no-tune-profile",
            "--slots", "auto", "--kv-quant", "auto", "--ctx-size", "256",
            "--cpu",
        ])
        .arg(&model_dir)
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
        if std::fs::read_to_string(&log).unwrap().contains("listening on http://") {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    let stderr = std::fs::read_to_string(&log).unwrap();
    assert!(stderr.contains("--slots auto -> "), "expected --slots auto log: {stderr}");
    let auto_kv_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.contains("serve: --kv-quant auto resolved to "))
        .collect();
    assert_eq!(auto_kv_lines.len(), 1, "expected exactly 1 --kv-quant auto log (no double-logging): {stderr}");
}

#[test]
fn serve_attn_auto_clears_override_and_allows_multi_model_fallback_while_explicit_flash_fails_closed() {
    use crate::cli::tune::profile_io::{ServeKnobs, TuneProfileEntry, write_tune_profile_atomic};
    use rustymetal::preflight::autotune::{ModelByteInventory, ServeProfile, current_tune_profile_key};
    use rustymetal::{Array, T1Thresholds, safetensors};
    use std::io::{Read, Write};
    use std::net::TcpStream;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let root = TmpPath::dir("serve-attn-auto-override", "run");
    let tiny = root.join("tiny");
    crate::write_tiny_model(&tiny);

    // 1. Single-model `serve --attn auto` and `--attn flash --attn auto` leave ATTN unset so
    //    `tune_profile.json` `attn=exact` applies, while explicit `--attn flash` blocks it.
    let inv = ModelByteInventory::from_path(&tiny).unwrap();
    write_tune_profile_atomic(&root.join("cache/rustymetal/tune_profile.json"), &TuneProfileEntry {
        key: current_tune_profile_key(&inv, ServeProfile::Auto),
        t1_thresholds: T1Thresholds { t1_gemm_min_m: 12, ..T1Thresholds::DEFAULT },
        serve_knobs: ServeKnobs { attn: "exact".into(), ..Default::default() },
        updated_unix_secs: 1,
    }).unwrap();
    let tiny_s = tiny.to_str().unwrap();
    for (tag, extra, expect_attn_applied) in [
        ("auto", &["--attn", "auto"][..], true),
        ("flash-then-auto", &["--attn", "flash", "--attn", "auto"][..], true),
        ("explicit-flash", &["--attn", "flash"][..], false),
    ] {
        let log = root.join(format!("single-{tag}.log"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .env("XDG_CONFIG_HOME", root.join("config"))
            .env("XDG_CACHE_HOME", root.join("cache"))
            .env("XDG_STATE_HOME", root.join("state"))
            .args(["serve", "--host", "127.0.0.1", "--port", "0", "--ctx-size", "128", tiny_s])
            .args(extra)
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
            if std::fs::read_to_string(&log).unwrap().contains("serve: applied tune_profile.json") {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = child.kill();
        let _ = child.wait();
        let stderr = std::fs::read_to_string(&log).unwrap();
        let line = stderr
            .lines()
            .find(|l| l.contains("serve: applied tune_profile.json"))
            .unwrap_or_else(|| panic!("{tag}: missing tune profile notice: {stderr}"));
        assert_eq!(line.contains("attn=exact"), expect_attn_applied, "{tag}: {line}");
    }

    // 2. Multi-`-m` router with a Flash-incompatible KV mode (`--kv-quant q4`, head_dim=64):
    //    `--attn auto` (and `--attn flash --attn auto`) falls back to Exact and serves HTTP 200,
    //    while explicit `--attn flash` stays fail-closed.
    let hd64 = root.join("hd64");
    std::fs::create_dir_all(&hd64).unwrap();
    std::fs::copy(tiny.join("tokenizer.json"), hd64.join("tokenizer.json")).unwrap();
    let (v, d, hd) = (64usize, 64usize, 64usize);
    std::fs::write(
        hd64.join("config.json"),
        format!(r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":{hd},"intermediate_size":64,"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#),
    ).unwrap();
    let mut tensors = Vec::new();
    for (name, shape) in [
        ("model.embed_tokens.weight", vec![v, d]),
        ("model.layers.0.self_attn.q_proj.weight", vec![hd, d]),
        ("model.layers.0.self_attn.k_proj.weight", vec![hd, d]),
        ("model.layers.0.self_attn.v_proj.weight", vec![hd, d]),
        ("model.layers.0.self_attn.o_proj.weight", vec![d, hd]),
        ("model.layers.0.mlp.gate_proj.weight", vec![64, d]),
        ("model.layers.0.mlp.up_proj.weight", vec![64, d]),
        ("model.layers.0.mlp.down_proj.weight", vec![d, 64]),
        ("model.layers.0.input_layernorm.weight", vec![d]),
        ("model.layers.0.post_attention_layernorm.weight", vec![d]),
        ("model.norm.weight", vec![d]),
        ("lm_head.weight", vec![v, d]),
    ] {
        let n: usize = shape.iter().product();
        let arr = Array::from_slice(&vec![0.01f32; n], &shape, Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
        tensors.push((name.to_string(), arr));
    }
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(hd64.join("model.safetensors"), &refs, &[]).unwrap();

    let ma = format!("a={}", hd64.display());
    let mb = format!("b={}", hd64.display());
    for (tag, extra, expect_ok) in [
        ("router-auto", &["--attn", "auto"][..], true),
        ("router-flash-auto", &["--attn", "flash", "--attn", "auto"][..], true),
        ("router-explicit-flash", &["--attn", "flash"][..], false),
    ] {
        let log = root.join(format!("{tag}.log"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args([
                "serve", "--host", "127.0.0.1", "--port", "0", "--no-tune-profile",
                "--ctx-size", "128", "--kv-quant", "q4", "-m", &ma, "-m", &mb,
            ])
            .args(extra)
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        let mut addr = None;
        while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
            let txt = std::fs::read_to_string(&log).unwrap();
            if let Some(pos) = txt.find("listening on http://") {
                let rest = &txt[pos + "listening on http://".len()..];
                if let Some(end) = rest.find(|c: char| c.is_whitespace()) {
                    addr = Some(rest[..end].to_string());
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let addr = addr.unwrap_or_else(|| {
            let _ = child.kill();
            let _ = child.wait();
            panic!("{tag}: router never bound: {}", std::fs::read_to_string(&log).unwrap());
        });
        let body = r#"{"model":"a","prompt":"hi","max_tokens":1,"temperature":0}"#;
        let req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let mut resp = String::new();
        while Instant::now() < deadline {
            if let Ok(mut stream) = TcpStream::connect(&addr) {
                stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
                stream.write_all(req.as_bytes()).unwrap();
                resp.clear();
                let _ = stream.read_to_string(&mut resp);
                if !resp.starts_with("HTTP/1.1 503") {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        let _ = child.kill();
        let _ = child.wait();
        if expect_ok {
            assert!(resp.starts_with("HTTP/1.1 200"), "{tag}: expected 200, got: {resp}");
        } else {
            assert!(!resp.starts_with("HTTP/1.1 200"), "{tag}: explicit flash must fail closed: {resp}");
            assert!(
                resp.contains("flash attention needs an 8-bit KV cache"),
                "{tag}: expected flash q4 refusal, got: {resp}"
            );
        }
    }
}
