//! Regression tests for Fix Packet guards: bounded layer expansion, slab overflow/cap,
//! MLX reserved key collisions, DeepSeek2/LFM2MoE gating, Gemma 4 HF/safetensors parity,
//! fail-closed partial-RoPE/value_length/YaRN/Hadamard checks, legacy split experts, and
//! NVFP4 / tensor geometry invariants.

use super::*;
use crate::gguf::{ArrayValue, GgmlType, Header, TensorInfo, Value};
use crate::json;
use crate::tmp_path::TmpPath;

fn ok<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> T {
    r.unwrap_or_else(|e| panic!("unexpected error: {e}"))
}

fn ti(name: &str, ty: GgmlType, dims: Vec<usize>) -> TensorInfo {
    let inner = dims.first().copied().unwrap_or(0);
    let bs = ty.block_size().max(1);
    let row_bytes = (inner / bs) * ty.type_size();
    let rows: usize = if dims.len() <= 1 { 1 } else { dims[1..].iter().product() };
    TensorInfo { name: name.into(), ty, dims, offset: 0, nbytes: rows * row_bytes }
}

fn hdr(metadata: Vec<(&str, Value)>, tensors: Vec<TensorInfo>) -> Header {
    Header {
        version: 3,
        alignment: 32,
        data_start: 0,
        metadata: metadata.into_iter().map(|(k, v)| (k.into(), v)).collect(),
        tensors,
    }
}

fn base_llama(extra: Vec<(&str, Value)>, tensors: Vec<TensorInfo>) -> Header {
    let mut md = vec![
        ("general.architecture", Value::String("llama".into())),
        ("llama.embedding_length", Value::U32(16)),
        ("llama.block_count", Value::U32(1)),
        ("llama.attention.head_count", Value::U32(2)),
        ("llama.attention.head_count_kv", Value::U32(2)),
        ("llama.feed_forward_length", Value::U32(32)),
        ("llama.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("llama.vocab_size", Value::U32(32)),
        ("llama.context_length", Value::U32(1024)),
    ];
    md.extend(extra);
    hdr(md, tensors)
}

#[test]
fn bounds_block_count_before_layer_expansion_gemma4_and_lfm2() {
    for &bad_blocks in &[u64::MAX, (MAX_SYNTH_LAYERS as u64) + 1] {
        // Hostile Gemma 4 header with absent head_count_kv (would panic on vec![0; usize::MAX]).
        let g4 = hdr(
            vec![
                ("general.architecture", Value::String("gemma4".into())),
                ("gemma4.embedding_length", Value::U32(8)),
                ("gemma4.block_count", Value::U64(bad_blocks)),
                ("gemma4.attention.head_count", Value::U32(2)),
                ("gemma4.feed_forward_length", Value::U32(16)),
                ("gemma4.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
                ("gemma4.attention.sliding_window", Value::U32(64)),
                ("gemma4.vocab_size", Value::U32(32)),
            ],
            vec![],
        );
        let dir = TmpPath::dir("rmx_synth_bounds", "g4");
        let err = write_hf_metadata_dir(&dir, &g4, &HfSynthOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected Gemma 4 block_count refusal for {bad_blocks}"));
        assert!(matches!(err, Error::Format(_)), "got {err:?}");
        assert!(!dir.join("config.json").exists(), "must fail before publication");
        assert!(matches!(
            plan_gguf_to_hf_tensors(&g4, MoeExportLayout::StackedSwitchMlp),
            Err(Error::Format(_))
        ));

        // Hostile LFM2 header with scalar head_count_kv broadcast.
        let lfm = hdr(
            vec![
                ("general.architecture", Value::String("lfm2".into())),
                ("lfm2.embedding_length", Value::U32(8)),
                ("lfm2.block_count", Value::U64(bad_blocks)),
                ("lfm2.attention.head_count", Value::U32(2)),
                ("lfm2.attention.head_count_kv", Value::U32(2)),
                ("lfm2.feed_forward_length", Value::U32(16)),
                ("lfm2.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
                ("lfm2.shortconv.l_cache", Value::U32(3)),
                ("lfm2.vocab_size", Value::U32(32)),
            ],
            vec![],
        );
        let dir2 = TmpPath::dir("rmx_synth_bounds", "lfm2");
        let err2 = write_hf_metadata_dir(&dir2, &lfm, &HfSynthOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected LFM2 block_count refusal for {bad_blocks}"));
        assert!(matches!(err2, Error::Format(_)), "got {err2:?}");
        assert!(!dir2.join("config.json").exists(), "must fail before publication");
        assert!(matches!(
            plan_gguf_to_hf_tensors(&lfm, MoeExportLayout::StackedSwitchMlp),
            Err(Error::Format(_))
        ));
    }
}

#[test]
fn plan_moe_expert_slabs_overflow_and_descriptor_cap() {
    let err_ovf = plan_moe_expert_slabs("overflow", usize::MAX, MOE_EXPERT_SLAB_BUDGET_BYTES, 1)
        .err()
        .unwrap_or_else(|| panic!("expected total-bytes overflow error"));
    assert!(matches!(err_ovf, Error::Format(_)), "got {err_ovf:?}");

    let err_cap = plan_moe_expert_slabs(
        "too_many_slabs",
        MAX_MOE_SLAB_DESCRIPTORS + 1,
        MOE_EXPERT_SLAB_BUDGET_BYTES,
        1,
    )
    .err()
    .unwrap_or_else(|| panic!("expected descriptor-cap refusal"));
    assert!(matches!(err_cap, Error::Unsupported(_)), "got {err_cap:?}");

    let slabs = ok(plan_moe_expert_slabs("small", 4, 16, 1));
    assert_eq!(slabs.len(), 1);
    assert_eq!(slabs[0].byte_len, 64);
}

#[test]
fn mlx_unquantized_modules_rejects_reserved_keys_and_parses_valid_control() {
    let h = base_llama(vec![], vec![]);
    for key in ["bits", "group_size", "mode"] {
        for quant in [
            TargetQuantMeta::MlxAffine {
                group_size: 64,
                bits: 4,
                unquantized_modules: vec![key.into()],
            },
            TargetQuantMeta::MlxFp4 {
                mode: MlxFp4Mode::Nvfp4,
                unquantized_modules: vec![key.into()],
            },
        ] {
            let dir = TmpPath::dir("rmx_synth_mlx_key", key);
            let err = write_hf_metadata_dir(
                &dir,
                &h,
                &HfSynthOptions { quant, torch_dtype: None, overwrite: false },
            )
            .err()
            .unwrap_or_else(|| panic!("expected reserved key refusal for {key}"));
            assert!(matches!(err, Error::InvalidArgument(_)), "got {err:?}");
            assert!(!dir.join("config.json").exists());
        }
    }

    // Valid control parses cleanly with no duplicate keys under strict json::parse.
    for quant in [
        TargetQuantMeta::MlxAffine {
            group_size: 64,
            bits: 4,
            unquantized_modules: vec!["model.layers.0.self_attn.q_proj".into()],
        },
        TargetQuantMeta::MlxFp4 {
            mode: MlxFp4Mode::Mxfp4,
            unquantized_modules: vec!["model.layers.0.self_attn.q_proj".into()],
        },
    ] {
        let cfg = ok(synthesize_hf_config(
            &h,
            &HfSynthOptions { quant, torch_dtype: None, overwrite: false },
        ));
        let j = ok(json::parse(&cfg));
        let q = j.get("quantization").unwrap_or_else(|| panic!("missing quantization"));
        assert_eq!(q.get("model.layers.0.self_attn.q_proj").and_then(json::Json::as_bool), Some(false));
    }
}

#[test]
fn deepseek2_expert_gating_func_strict_match() {
    let mk = |gating: Option<u32>| {
        let mut md = vec![
            ("general.architecture", Value::String("deepseek2".into())),
            ("deepseek2.embedding_length", Value::U32(16)),
            ("deepseek2.block_count", Value::U32(1)),
            ("deepseek2.attention.head_count", Value::U32(2)),
            ("deepseek2.attention.kv_lora_rank", Value::U32(8)),
            ("deepseek2.rope.dimension_count", Value::U32(4)),
            ("deepseek2.attention.key_length", Value::U32(8)),
            ("deepseek2.feed_forward_length", Value::U32(32)),
            ("deepseek2.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("deepseek2.vocab_size", Value::U32(32)),
            ("deepseek2.expert_count", Value::U32(4)),
            ("deepseek2.expert_used_count", Value::U32(2)),
            ("deepseek2.expert_feed_forward_length", Value::U32(16)),
        ];
        if let Some(g) = gating {
            md.push(("deepseek2.expert_gating_func", Value::U32(g)));
        }
        hdr(md, vec![])
    };

    for (gating, expected) in [(None, "softmax"), (Some(1), "softmax"), (Some(2), "sigmoid")] {
        let cfg = ok(synthesize_hf_config(&mk(gating), &HfSynthOptions::default()));
        let j = ok(json::parse(&cfg));
        assert_eq!(j.get("scoring_func").and_then(json::Json::as_str), Some(expected));
    }
    for bad in [0u32, 3, 4] {
        let err = synthesize_hf_config(&mk(Some(bad)), &HfSynthOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected Unsupported for deepseek2 gating {bad}"));
        assert!(matches!(err, Error::Unsupported(_)), "got {err:?}");
    }
}

#[test]
fn gemma4_parity_ple_shared_kv_double_wide_moe_and_yarn_refusal() {
    let base_tensors = || {
        vec![
            ti("token_embd.weight", GgmlType::BF16, vec![16, 32]),
            ti("output_norm.weight", GgmlType::F32, vec![16]),
            ti("per_layer_token_embd.weight", GgmlType::BF16, vec![8, 32]),
            ti("per_layer_model_proj.weight", GgmlType::BF16, vec![16, 32]),
            ti("per_layer_proj_norm.weight", GgmlType::F32, vec![8]),
            // Layer 0 (SWA donor) + Layer 1 (full donor WITH attn_v.weight)
            ti("blk.0.attn_v.weight", GgmlType::BF16, vec![16, 16]),
            ti("blk.1.attn_v.weight", GgmlType::BF16, vec![16, 16]),
            // Layer 2 (SWA KV-shared) + Layer 3 (full KV-shared, NO attn_v.weight!)
            ti("blk.0.ffn_gate_inp.weight", GgmlType::F32, vec![16, 4]),
            ti("blk.0.ffn_gate_inp.scale", GgmlType::F32, vec![16]),
            ti("blk.0.ffn_gate_exps.weight", GgmlType::BF16, vec![16, 8, 4]),
            ti("blk.0.ffn_up_exps.weight", GgmlType::BF16, vec![16, 8, 4]),
            ti("blk.0.ffn_down_exps.weight", GgmlType::BF16, vec![8, 16, 4]),
            ti("blk.0.ffn_down_exps.scale", GgmlType::F32, vec![4]),
            ti("blk.0.pre_ffw_norm_2.weight", GgmlType::F32, vec![16]),
            ti("blk.0.post_ffw_norm_1.weight", GgmlType::F32, vec![16]),
            ti("blk.0.post_ffw_norm_2.weight", GgmlType::F32, vec![16]),
        ]
    };
    let mk_g4 = |extra: Vec<(&str, Value)>, tensors: Vec<TensorInfo>| {
        let mut md = vec![
            ("general.architecture", Value::String("gemma4".into())),
            ("gemma4.embedding_length", Value::U32(16)),
            ("gemma4.block_count", Value::U32(4)),
            ("gemma4.attention.head_count", Value::U32(2)),
            ("gemma4.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![2, 2, 0, 0]))),
            ("gemma4.attention.key_length", Value::U32(8)),
            ("gemma4.attention.key_length_swa", Value::U32(8)),
            ("gemma4.attention.sliding_window", Value::U32(64)),
            (
                "gemma4.attention.sliding_window_pattern",
                Value::Array(ArrayValue::Bool(vec![true, false, true, false])),
            ),
            ("gemma4.attention.shared_kv_layers", Value::U32(2)),
            ("gemma4.feed_forward_length", Value::Array(ArrayValue::U32(vec![16, 16, 32, 32]))),
            ("gemma4.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("gemma4.vocab_size", Value::U32(32)),
            ("gemma4.embedding_length_per_layer_input", Value::U32(8)),
            ("gemma4.expert_count", Value::U32(4)),
            ("gemma4.expert_used_count", Value::U32(2)),
            ("gemma4.expert_feed_forward_length", Value::U32(8)),
        ];
        md.extend(extra);
        hdr(md, tensors)
    };

    let h = mk_g4(vec![], base_tensors());
    let cfg = ok(synthesize_hf_config(&h, &HfSynthOptions::default()));
    let j = ok(json::parse(&cfg));
    // Layer 3 is KV-shared and lacks attn_v, but donor global layer 1 has attn_v -> k_eq_v MUST be false!
    assert_eq!(j.get("attention_k_eq_v").and_then(json::Json::as_bool), Some(false));
    assert_eq!(j.get("num_kv_shared_layers").and_then(json::Json::as_u64), Some(2));
    assert_eq!(j.get("use_double_wide_mlp").and_then(json::Json::as_bool), Some(true));
    assert_eq!(j.get("enable_moe_block").and_then(json::Json::as_bool), Some(true));
    assert_eq!(j.get("top_k_experts").and_then(json::Json::as_u64), Some(2));
    assert_eq!(j.get("hidden_size_per_layer_input").and_then(json::Json::as_u64), Some(8));

    // Plan tensor names: PLE uses "model." prefix, model-owned .scale preserved, MoE norms aligned.
    let plan = ok(plan_gguf_to_hf_tensors(&h, MoeExportLayout::StackedSwitchMlp));
    let names: Vec<&str> = plan.iter().map(|p| p.hf_name.as_str()).collect();
    assert!(names.contains(&"model.embed_tokens_per_layer.weight"), "{names:?}");
    assert!(names.contains(&"model.per_layer_model_projection.weight"), "{names:?}");
    assert!(names.contains(&"model.per_layer_projection_norm.weight"), "{names:?}");
    assert!(!names.iter().any(|n| n.starts_with("model.language_model.")), "{names:?}");
    assert!(names.contains(&"model.layers.0.router.proj.weight"), "{names:?}");
    assert!(names.contains(&"model.layers.0.router.scale"), "{names:?}");
    assert!(names.contains(&"model.layers.0.router.per_expert_scale"), "{names:?}");
    assert!(names.contains(&"model.layers.0.pre_feedforward_layernorm_2.weight"), "{names:?}");
    assert!(names.contains(&"model.layers.0.post_feedforward_layernorm_1.weight"), "{names:?}");
    assert!(names.contains(&"model.layers.0.post_feedforward_layernorm_2.weight"), "{names:?}");

    // When donor layer 1 genuinely omits attn_v.weight -> attention_k_eq_v = true.
    let mut no_v_tensors = base_tensors();
    no_v_tensors.retain(|t| t.name != "blk.1.attn_v.weight");
    let cfg_keqv = ok(synthesize_hf_config(&mk_g4(vec![], no_v_tensors), &HfSynthOptions::default()));
    let j_keqv = ok(json::parse(&cfg_keqv));
    assert_eq!(j_keqv.get("attention_k_eq_v").and_then(json::Json::as_bool), Some(true));

    // shared_kv_layers >= num_layers -> Error::Format.
    let mut bad_skv = mk_g4(vec![], base_tensors());
    bad_skv.metadata.retain(|(k, _)| k != "gemma4.attention.shared_kv_layers");
    bad_skv.metadata.push(("gemma4.attention.shared_kv_layers".into(), Value::U32(4)));
    assert!(matches!(synthesize_hf_config(&bad_skv, &HfSynthOptions::default()), Err(Error::Format(_))));

    // Unsupported per-layer FFN pattern -> Error::Unsupported.
    let mut bad_ffn = mk_g4(vec![], base_tensors());
    bad_ffn.metadata.retain(|(k, _)| k != "gemma4.feed_forward_length");
    bad_ffn.metadata.push((
        "gemma4.feed_forward_length".into(),
        Value::Array(ArrayValue::U32(vec![16, 20, 32, 32])),
    ));
    assert!(matches!(synthesize_hf_config(&bad_ffn, &HfSynthOptions::default()), Err(Error::Unsupported(_))));

    // NVFP4 on Gemma 4 ffn_down_exps or ffn_gate_inp -> Error::Unsupported (model-owned .scale collision).
    let mut nvfp4_down = base_tensors();
    for t in &mut nvfp4_down {
        if t.name == "blk.0.ffn_down_exps.weight" {
            *t = ti("blk.0.ffn_down_exps.weight", GgmlType::NVFP4, vec![64, 16, 4]);
        }
    }
    assert!(matches!(
        plan_gguf_to_hf_tensors(&mk_g4(vec![], nvfp4_down), MoeExportLayout::StackedSwitchMlp),
        Err(Error::Unsupported(_))
    ));
    let mut nvfp4_router = base_tensors();
    for t in &mut nvfp4_router {
        if t.name == "blk.0.ffn_gate_inp.weight" {
            *t = ti("blk.0.ffn_gate_inp.weight", GgmlType::NVFP4, vec![64, 4]);
        }
    }
    assert!(matches!(
        plan_gguf_to_hf_tensors(&mk_g4(vec![], nvfp4_router), MoeExportLayout::StackedSwitchMlp),
        Err(Error::Unsupported(_))
    ));

    // Gemma 4 YaRN / scale_linear / SWA partial RoPE / SWA asymmetric value_length -> Error::Unsupported.
    for extra in [
        vec![("gemma4.rope.scaling.type", Value::String("yarn".into())), ("gemma4.rope.scaling.factor", Value::F32(2.0))],
        vec![("gemma4.rope.scale_linear", Value::F32(2.0))],
        vec![("gemma4.attention.value_length_swa", Value::U32(4))],
        vec![("gemma4.rope.dimension_count_swa", Value::U32(4))],
    ] {
        assert!(matches!(
            synthesize_hf_config(&mk_g4(extra, base_tensors()), &HfSynthOptions::default()),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn fail_closed_partial_rope_value_length_yarn_combo_and_hadamard_planner() {
    // Partial RoPE & asymmetric value_length on non-DeepSeek2.
    assert!(matches!(
        synthesize_hf_config(&base_llama(vec![("llama.rope.dimension_count", Value::U32(4))], vec![]), &HfSynthOptions::default()),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        synthesize_hf_config(&base_llama(vec![("llama.attention.value_length", Value::U32(4))], vec![]), &HfSynthOptions::default()),
        Err(Error::Unsupported(_))
    ));

    // Combined YaRN + scale_linear != 1.0 -> Error::Unsupported.
    let yarn_combo = base_llama(
        vec![
            ("llama.rope.scaling.type", Value::String("yarn".into())),
            ("llama.rope.scaling.factor", Value::F32(2.0)),
            ("llama.rope.scale_linear", Value::F32(1.5)),
        ],
        vec![],
    );
    assert!(matches!(synthesize_hf_config(&yarn_combo, &HfSynthOptions::default()), Err(Error::Unsupported(_))));

    // Non-positive YaRN factor -> Error::Format.
    for bad_f in [0.0f32, -2.0f32] {
        let h = base_llama(
            vec![
                ("llama.rope.scaling.type", Value::String("yarn".into())),
                ("llama.rope.scaling.factor", Value::F32(bad_f)),
            ],
            vec![],
        );
        assert!(matches!(synthesize_hf_config(&h, &HfSynthOptions::default()), Err(Error::Format(_))));
    }

    // prism.hadamard.version refused by plan_gguf_to_hf_tensors too.
    let hada = base_llama(vec![("prism.hadamard.version", Value::U32(1))], vec![]);
    assert!(matches!(
        plan_gguf_to_hf_tensors(&hada, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn lfm2moe_alignment_legacy_split_validation_nvfp4_and_geometry_guards() {
    // 1. Lfm2Moe config & planner alignment + gating + l_cache + RoPE scaling checks.
    let mk_lfm2_moe = |extra: Vec<(&str, Value)>| {
        let mut md = vec![
            ("general.architecture", Value::String("lfm2moe".into())),
            ("lfm2moe.embedding_length", Value::U32(16)),
            ("lfm2moe.block_count", Value::U32(2)),
            ("lfm2moe.attention.head_count", Value::Array(ArrayValue::U32(vec![2, 2]))),
            ("lfm2moe.attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 2]))),
            ("lfm2moe.feed_forward_length", Value::U32(32)),
            ("lfm2moe.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("lfm2moe.shortconv.l_cache", Value::U32(3)),
            ("lfm2moe.vocab_size", Value::U32(32)),
            ("lfm2moe.expert_count", Value::U32(2)),
            ("lfm2moe.expert_used_count", Value::U32(1)),
            ("lfm2moe.expert_feed_forward_length", Value::U32(16)),
            ("lfm2moe.expert_gating_func", Value::U32(2)),
            ("lfm2moe.expert_weights_scale", Value::F32(1.5)),
        ];
        md.extend(extra);
        hdr(
            md,
            vec![
                ti("blk.1.ffn_gate_inp.weight", GgmlType::BF16, vec![16, 2]),
                ti("blk.1.exp_probs_b.bias", GgmlType::F32, vec![2]),
                ti("blk.1.ffn_gate_exps.weight", GgmlType::BF16, vec![16, 16, 2]),
                ti("blk.1.ffn_up_exps.weight", GgmlType::BF16, vec![16, 16, 2]),
                ti("blk.1.ffn_down_exps.weight", GgmlType::BF16, vec![16, 16, 2]),
            ],
        )
    };
    let lfm_h = mk_lfm2_moe(vec![]);
    let lfm_cfg = ok(synthesize_hf_config(&lfm_h, &HfSynthOptions::default()));
    let j_lfm = ok(json::parse(&lfm_cfg));
    assert_eq!(j_lfm.get("scoring_func").and_then(json::Json::as_str), Some("sigmoid"));
    assert_eq!(j_lfm.get("routed_scaling_factor").and_then(json::Json::as_f64), Some(1.5));

    let p_stack = ok(plan_gguf_to_hf_tensors(&lfm_h, MoeExportLayout::StackedSwitchMlp));
    let names_stack: Vec<&str> = p_stack.iter().map(|p| p.hf_name.as_str()).collect();
    assert!(names_stack.contains(&"model.layers.1.feed_forward.gate.weight"), "{names_stack:?}");
    assert!(names_stack.contains(&"model.layers.1.feed_forward.expert_bias"), "{names_stack:?}");
    assert!(names_stack.contains(&"model.layers.1.feed_forward.switch_mlp.gate_proj.weight"), "{names_stack:?}");

    let p_split = ok(plan_gguf_to_hf_tensors(&lfm_h, MoeExportLayout::SplitPerExpert));
    let names_split: Vec<&str> = p_split.iter().map(|p| p.hf_name.as_str()).collect();
    assert!(names_split.contains(&"model.layers.1.feed_forward.experts.0.gate_proj.weight"), "{names_split:?}");
    assert!(names_split.contains(&"model.layers.1.feed_forward.experts.1.down_proj.weight"), "{names_split:?}");

    // Non-sigmoid gating on Lfm2Moe -> Error::Unsupported.
    let mut bad_lfm_gate = mk_lfm2_moe(vec![]);
    bad_lfm_gate.metadata.retain(|(k, _)| k != "lfm2moe.expert_gating_func");
    bad_lfm_gate.metadata.push(("lfm2moe.expert_gating_func".into(), Value::U32(1)));
    assert!(matches!(synthesize_hf_config(&bad_lfm_gate, &HfSynthOptions::default()), Err(Error::Unsupported(_))));

    // LFM2 non-identity RoPE scaling -> Error::Unsupported; l_cache < 2 -> Error::Format.
    let lfm_yarn = mk_lfm2_moe(vec![
        ("lfm2moe.rope.scaling.type", Value::String("yarn".into())),
        ("lfm2moe.rope.scaling.factor", Value::F32(2.0)),
    ]);
    assert!(matches!(synthesize_hf_config(&lfm_yarn, &HfSynthOptions::default()), Err(Error::Unsupported(_))));
    let mut bad_lcache = mk_lfm2_moe(vec![]);
    bad_lcache.metadata.retain(|(k, _)| k != "lfm2moe.shortconv.l_cache");
    bad_lcache.metadata.push(("lfm2moe.shortconv.l_cache".into(), Value::U32(1)));
    assert!(matches!(synthesize_hf_config(&bad_lcache, &HfSynthOptions::default()), Err(Error::Format(_))));

    // Nanbeige num_loops == 0 -> Error::Format.
    let nb0 = hdr(
        vec![
            ("general.architecture", Value::String("nanbeige".into())),
            ("nanbeige.embedding_length", Value::U32(16)),
            ("nanbeige.block_count", Value::U32(1)),
            ("nanbeige.attention.head_count", Value::U32(2)),
            ("nanbeige.feed_forward_length", Value::U32(32)),
            ("nanbeige.attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
            ("nanbeige.vocab_size", Value::U32(32)),
            ("nanbeige.num_loops", Value::U32(0)),
        ],
        vec![],
    );
    assert!(matches!(synthesize_hf_config(&nb0, &HfSynthOptions::default()), Err(Error::Format(_))));

    // 2. Legacy split expert validation.
    let mk_split = |tensors: Vec<TensorInfo>| {
        base_llama(
            vec![
                ("llama.expert_count", Value::U32(2)),
                ("llama.expert_used_count", Value::U32(1)),
            ],
            tensors,
        )
    };
    let good_split = mk_split(vec![
        ti("blk.0.ffn_gate.0.weight", GgmlType::BF16, vec![16, 32]),
        ti("blk.0.ffn_gate.1.weight", GgmlType::BF16, vec![16, 32]),
    ]);
    assert_eq!(ok(plan_gguf_to_hf_tensors(&good_split, MoeExportLayout::SplitPerExpert)).len(), 2);
    assert!(matches!(
        plan_gguf_to_hf_tensors(&good_split, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Unsupported(_))
    ));
    // Out-of-range expert index.
    let bad_ex = mk_split(vec![
        ti("blk.0.ffn_gate.0.weight", GgmlType::BF16, vec![16, 32]),
        ti("blk.0.ffn_gate.2.weight", GgmlType::BF16, vec![16, 32]),
    ]);
    assert!(matches!(plan_gguf_to_hf_tensors(&bad_ex, MoeExportLayout::SplitPerExpert), Err(Error::Format(_))));
    // Packed + split mix.
    let mixed = mk_split(vec![
        ti("blk.0.ffn_gate_exps.weight", GgmlType::BF16, vec![16, 32, 2]),
        ti("blk.0.ffn_gate.0.weight", GgmlType::BF16, vec![16, 32]),
        ti("blk.0.ffn_gate.1.weight", GgmlType::BF16, vec![16, 32]),
    ]);
    assert!(matches!(plan_gguf_to_hf_tensors(&mixed, MoeExportLayout::SplitPerExpert), Err(Error::Format(_))));
    // Shape / dtype mismatch.
    let bad_shape = mk_split(vec![
        ti("blk.0.ffn_gate.0.weight", GgmlType::BF16, vec![16, 32]),
        ti("blk.0.ffn_gate.1.weight", GgmlType::F16, vec![16, 32]),
    ]);
    assert!(matches!(plan_gguf_to_hf_tensors(&bad_shape, MoeExportLayout::SplitPerExpert), Err(Error::Format(_))));

    // 3. NVFP4 n == 0 and scale overflow guards.
    assert!(matches!(
        validate_nvfp4_scales("blk.0.attn_q.scale", GgmlType::F32, &[], 0, 0),
        Err(Error::Format(_))
    ));
    let zero_scale_h = base_llama(
        vec![],
        vec![
            ti("blk.0.ffn_gate.weight", GgmlType::NVFP4, vec![64, 16]),
            TensorInfo {
                name: "blk.0.ffn_gate.scale".into(),
                ty: GgmlType::F32,
                dims: vec![0],
                offset: 0,
                nbytes: 0,
            },
        ],
    );
    assert!(matches!(
        plan_gguf_to_hf_tensors(&zero_scale_h, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Format(_))
    ));
    let ovf_scale_h = base_llama(
        vec![],
        vec![
            ti("blk.0.ffn_gate.weight", GgmlType::NVFP4, vec![64, 16]),
            TensorInfo {
                name: "blk.0.ffn_gate.scale".into(),
                ty: GgmlType::F32,
                dims: vec![usize::MAX, 2],
                offset: 0,
                nbytes: 0,
            },
        ],
    );
    assert!(matches!(
        plan_gguf_to_hf_tensors(&ovf_scale_h, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Format(_))
    ));

    // 4. Planner geometry checks (non-divisible hidden/heads, key_length=0, bad block_size, bad nbytes).
    let mut bad_div = base_llama(vec![], vec![]);
    bad_div.metadata.retain(|(k, _)| k != "llama.embedding_length");
    bad_div.metadata.push(("llama.embedding_length".into(), Value::U32(15)));
    assert!(matches!(
        plan_gguf_to_hf_tensors(&bad_div, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Format(_))
    ));
    let zero_kl = base_llama(vec![("llama.attention.key_length", Value::U32(0))], vec![]);
    assert!(matches!(
        plan_gguf_to_hf_tensors(&zero_kl, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Format(_))
    ));
    let bad_bs = base_llama(
        vec![],
        vec![TensorInfo {
            name: "blk.0.ffn_gate.weight".into(),
            ty: GgmlType::Q4_0,
            dims: vec![17, 16],
            offset: 0,
            nbytes: 0,
        }],
    );
    assert!(matches!(
        plan_gguf_to_hf_tensors(&bad_bs, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Format(_))
    ));
    let bad_nbytes = base_llama(
        vec![],
        vec![TensorInfo {
            name: "blk.0.ffn_gate.weight".into(),
            ty: GgmlType::BF16,
            dims: vec![16, 32],
            offset: 0,
            nbytes: 123,
        }],
    );
    assert!(matches!(
        plan_gguf_to_hf_tensors(&bad_nbytes, MoeExportLayout::StackedSwitchMlp),
        Err(Error::Format(_))
    ));
}
