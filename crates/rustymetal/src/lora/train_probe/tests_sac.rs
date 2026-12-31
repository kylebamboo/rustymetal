#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::detached::{
    detached_fresh_ema_need, detached_phase_b_need, detached_resume_need,
    run_detached_fresh_plan_preflight, run_detached_resume_preflight_with_base_weights,
};
use super::headers::inspect_train_header;
use super::tests_fixtures::{
    facts_with_wired, fresh_tmp_dir, write_gemma4_gguf_array_meta, write_tiny_hf_gemma4_dir,
};
use crate::gguf::{ArrayValue, GgmlType, GgufHeaderPlan, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::lora::checkpoint::{AdamWState, LrScheduleState, SavedTrainPlan, TrainerState};
use crate::lora::{
    EmaMemoryFootprint, SacLayerRootWidths, TrainingMemorySpec, attn_vjp_scratch_bytes,
    chunked_logit_bytes, layer_live_tape_bytes,
};
use crate::nn::{ERR_SAC_UNSUPPORTED_MODEL, LlamaModel, TrainingCheckpointSchedule};
use crate::preflight::{Facts, planned_gguf_training_weight_bytes, run_with_facts};
use crate::{Array, Device, Dtype, Error, safetensors};
use std::path::Path;

fn dummy_sac_state(batch: usize) -> TrainerState {
    TrainerState {
        checkpoint_id: "0".repeat(64),
        base_model_sha256: "0".repeat(64),
        tokenizer_sha256: "0".repeat(64),
        model_arch_fingerprint: "v1".into(),
        peft_type: "LORA".into(),
        peft_experts: false,
        seed: 0,
        dropout_bits: 0,
        completed_steps: 0,
        dropout_step: 0,
        next_example_idx: 0,
        epoch: 0,
        dataset_len: 1,
        dataset_sha256: "0".repeat(64),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        batch,
        accum: 1,
        optimizer_kind: "adamw".into(),
        save_reason: None,
        lr_schedule: LrScheduleState {
            kind: crate::optim::LrScheduleKind::Constant,
            max_lr_bits: 1e-3f32.to_bits(),
            min_lr_bits: 0,
            warmup_steps: 0,
            total_steps: 4,
        },
        adamw: Some(AdamWState {
            b1_bits: 0.9f32.to_bits(),
            b2_bits: 0.999f32.to_bits(),
            eps_bits: 1e-8f32.to_bits(),
            weight_decay_bits: 0,
            loraplus_lr_ratio_bits: 1.0f32.to_bits(),
            lr_mults_bits: vec![],
            wd_mults_bits: vec![],
        }),
        riemannion: None,
        adapter_model_sha256: "0".repeat(64),
        adapter_config_sha256: "0".repeat(64),
        optimizer_state_sha256: "0".repeat(64),
        wsp_patch_digest: None,
        train_plan: Some(SavedTrainPlan::Sac),
        ema: None,
        preference_objective: None,
        rl_objective: None,
        nb_lora: None,
        params: vec![],
    }
}

fn write_mixed_hf_qwen3(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = r#"{"model_type":"qwen3","torch_dtype":"bfloat16","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":1024,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut owned: Vec<(String, Array)> = Vec::new();
    let mut push = |name: String, shape: &[usize], dt: Dtype, val: f32| {
        let n: usize = shape.iter().product();
        let a = Array::from_slice(&vec![val; n], shape, Device::Cpu).unwrap();
        let a = if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() };
        owned.push((name, a));
    };
    push("model.embed_tokens.weight".into(), &[1024, 64], Dtype::BF16, 0.1);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        // F32 Q/K/V weights (mixed over BF16 residual), BF16 O and MLP.
        push(format!("{p}.self_attn.q_proj.weight"), &[128, 64], Dtype::F32, 0.05);
        push(format!("{p}.self_attn.k_proj.weight"), &[64, 64], Dtype::F32, 0.05);
        push(format!("{p}.self_attn.v_proj.weight"), &[64, 64], Dtype::F32, 0.05);
        push(format!("{p}.self_attn.o_proj.weight"), &[64, 128], Dtype::BF16, 0.05);
        push(format!("{p}.self_attn.q_norm.weight"), &[32], Dtype::BF16, 1.0);
        push(format!("{p}.self_attn.k_norm.weight"), &[32], Dtype::BF16, 1.0);
        push(format!("{p}.input_layernorm.weight"), &[64], Dtype::BF16, 1.0);
        push(format!("{p}.post_attention_layernorm.weight"), &[64], Dtype::BF16, 1.0);
        push(format!("{p}.mlp.gate_proj.weight"), &[128, 64], Dtype::BF16, 0.05);
        push(format!("{p}.mlp.up_proj.weight"), &[128, 64], Dtype::BF16, 0.05);
        push(format!("{p}.mlp.down_proj.weight"), &[64, 128], Dtype::BF16, 0.05);
    }
    push("model.norm.weight".into(), &[64], Dtype::BF16, 1.0);
    let refs: Vec<(&str, &Array)> = owned.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn write_mixed_gguf_qwen3(path: &Path, vocab: usize, untied: bool, qkv_f32: bool) {
    let (n_layers, d, h, hkv, hd, im) = (2usize, 64usize, 4usize, 2usize, 32usize, 128usize);
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(n_layers as u32)),
        ("qwen3.context_length".into(), Value::U32(512)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(im as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(h as u32)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(hkv as u32)),
        ("qwen3.attention.key_length".into(), Value::U32(hd as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
    ];
    let qkv_ty = if qkv_f32 { GgmlType::F32 } else { GgmlType::BF16 };
    let emb_ty = if qkv_f32 { GgmlType::BF16 } else { GgmlType::F32 };
    let mut specs = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>| {
        let elems: usize = dims.iter().product();
        let bpe = if ty == GgmlType::F32 { 4 } else { 2 };
        specs.push(TensorSpec { name, ty, dims });
        payloads.push(vec![0u8; elems * bpe]);
    };
    add("token_embd.weight".into(), emb_ty, vec![d, vocab]);
    for i in 0..n_layers {
        add(format!("blk.{i}.attn_norm.weight"), GgmlType::F32, vec![d]);
        add(format!("blk.{i}.attn_q.weight"), qkv_ty, vec![d, h * hd]);
        add(format!("blk.{i}.attn_k.weight"), qkv_ty, vec![d, hkv * hd]);
        add(format!("blk.{i}.attn_v.weight"), qkv_ty, vec![d, hkv * hd]);
        add(format!("blk.{i}.attn_q_norm.weight"), GgmlType::F32, vec![hd]);
        add(format!("blk.{i}.attn_k_norm.weight"), GgmlType::F32, vec![hd]);
        add(format!("blk.{i}.attn_output.weight"), GgmlType::BF16, vec![h * hd, d]);
        add(format!("blk.{i}.ffn_norm.weight"), GgmlType::F32, vec![d]);
        add(format!("blk.{i}.ffn_gate.weight"), GgmlType::BF16, vec![d, im]);
        add(format!("blk.{i}.ffn_up.weight"), GgmlType::BF16, vec![d, im]);
        add(format!("blk.{i}.ffn_down.weight"), GgmlType::BF16, vec![im, d]);
    }
    add("output_norm.weight".into(), GgmlType::F32, vec![d]);
    if untied {
        add("output.weight".into(), emb_ty, vec![d, vocab]);
    }
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for p in &payloads {
        w.write_tensor(p).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn sac_detached_mixed_dtype_and_gemma4_refusal() {
    use crate::gguf::Gguf;
    use crate::lora::{DpoMemoryMode, ScheduleTrainShape, estimate_exact_activations_and_logits};

    let root = fresh_tmp_dir("sac_det_mixed");

    // 1. HF preserves mixed roots and bills 61,440 B/layer. Default GGUF loading casts to BF16.
    let hf_dir = root.join("hf_mixed");
    write_mixed_hf_qwen3(&hf_dir);
    let gguf_path = root.join("gguf_mixed.gguf");
    write_mixed_gguf_qwen3(&gguf_path, 1024, false, true);

    let maps_before = crate::weight_file_mappings_created();
    let topo_hf = inspect_train_header(&hf_dir, false).unwrap();
    let topo_gg = inspect_train_header(&gguf_path, false).unwrap();
    assert_eq!(crate::weight_file_mappings_created(), maps_before, "header inspection must not mmap");

    let spec_hf = topo_hf.memory_spec.as_ref().unwrap();
    let spec_gg = topo_gg.memory_spec.as_ref().unwrap();
    let want_widths = SacLayerRootWidths {
        x_in_dt: 2, q_dt: 4, k_dt: 4, v_dt: 4, o_dt: 2, gate_dt: 2, up_dt: 2, down_dt: 2,
    };
    assert_eq!(spec_hf.sac_root_widths, vec![want_widths; 2]);
    assert_eq!(spec_gg.sac_root_widths, vec![SacLayerRootWidths::uniform(2); 2]);

    let want_act_plus_logits = 2 * 61_440u64
        + layer_live_tape_bytes(&spec_hf.layers[0], 64, 1, 32, 2)
        + attn_vjp_scratch_bytes(&spec_hf.layers[0], 1, 32, 2)
        + chunked_logit_bytes(1024);

    let st = dummy_sac_state(1);
    let mut need_hf = detached_resume_need(&hf_dir, false, &st, 0, false, false, (32, 32)).unwrap();
    assert_eq!(crate::weight_file_mappings_created(), maps_before, "hf_mixed: detached resume must not mmap");
    assert_eq!(need_hf.activation_bytes, want_act_plus_logits, "hf_mixed: mixed SAC detached subtotal mismatch");
    need_hf.pool_bytes = 0;
    let mid_budget = need_hf.total() - 12_288;
    let tight = facts_with_wired(mid_budget);
    let err = run_with_facts(&need_hf, &tight, false, false).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "hf_mixed: intermediate budget must refuse, got {err:?}");

    let mut need_gg = detached_resume_need(&gguf_path, false, &st, 0, false, false, (32, 32)).unwrap();
    assert_eq!(crate::weight_file_mappings_created(), maps_before, "gguf_mixed: detached resume must not mmap");

    // Verify loaded model TrainingMemorySpec matches detached header spec identically.
    let loaded_hf = LlamaModel::load(&hf_dir, Device::Cpu).unwrap();
    assert_eq!(*spec_hf, TrainingMemorySpec::from_model(&loaded_hf).unwrap());
    let loaded_gg = Gguf::open(&gguf_path, Device::Cpu).unwrap().load_model().unwrap();
    let loaded_spec_gg = TrainingMemorySpec::from_model(&loaded_gg).unwrap();
    assert_eq!(*spec_gg, loaded_spec_gg);
    let shape = ScheduleTrainShape { batch: 1, seq_len: 32, dpo: DpoMemoryMode::None };
    let (act, logits) = estimate_exact_activations_and_logits(&loaded_spec_gg, &TrainingCheckpointSchedule::Sac, shape);
    assert_eq!(need_gg.activation_bytes, act + logits);

    need_gg.pool_bytes = 0;
    let uniform_total = need_gg.total();
    let mid_budget = uniform_total + (want_act_plus_logits - need_gg.activation_bytes) / 2;
    let maps_before_admission = crate::weight_file_mappings_created();
    run_with_facts(&need_gg, &facts_with_wired(mid_budget), false, false).unwrap();
    let err = run_with_facts(&need_gg, &facts_with_wired(uniform_total - 1), false, false).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref s) if s.contains("exceeds the effective Metal wired limit")), "gguf_mixed: below-budget refusal, got {err:?}");
    assert_eq!(crate::weight_file_mappings_created(), maps_before_admission, "gguf_mixed: budget checks must not mmap");

    // Unresolvable safetensors header (config-only dir with stub weights) falls back conservatively
    // to 4 bytes/elem per root so it never undercounts mixed F32 roots.
    let hf_stub = root.join("hf_stub");
    std::fs::create_dir_all(&hf_stub).unwrap();
    std::fs::copy(hf_dir.join("config.json"), hf_stub.join("config.json")).unwrap();
    std::fs::write(hf_stub.join("model.safetensors"), b"STUB").unwrap();
    let topo_stub = inspect_train_header(&hf_stub, false).unwrap();
    assert_eq!(
        topo_stub.memory_spec.unwrap().sac_root_widths,
        vec![SacLayerRootWidths::uniform(4); 2],
        "unresolved header must use conservative 4-byte SAC root widths"
    );

    // 2. Gemma 4 HF & GGUF (resident `memory_spec: Some(...)`, `sac_supported: false`) MUST fail
    //    closed across ALL detached public library APIs when `schedule == Sac`!
    let g4_gguf = root.join("g4_arr.gguf");
    write_gemma4_gguf_array_meta(&g4_gguf);
    let g4_hf = root.join("g4_hf");
    write_tiny_hf_gemma4_dir(&g4_hf);
    let big_facts = facts_with_wired(64u64 << 30);
    let ema_fp = EmaMemoryFootprint::from_param_specs(&[(1024, false)], false);

    for (tag, path) in [("g4_gguf", g4_gguf.as_path()), ("g4_hf", g4_hf.as_path())] {
        let topo = inspect_train_header(path, false).unwrap();
        assert!(topo.memory_spec.is_some() && !topo.sac_supported, "{tag}: fixture must be resident Gemma 4");
        let e1 = detached_resume_need(path, false, &st, 0, false, false, (16, 16)).unwrap_err();
        assert!(
            matches!(e1, Error::Unsupported(ref s) if s == ERR_SAC_UNSUPPORTED_MODEL),
            "{tag}: detached_resume_need must refuse SAC, got {e1:?}"
        );
        let e2 = run_detached_fresh_plan_preflight(
            path, Device::Cpu, None, false, 1024, None, &TrainingCheckpointSchedule::Sac,
            1, false, false, (16, 16), &big_facts, false,
        )
        .unwrap_err();
        assert!(
            matches!(e2, Error::Unsupported(ref s) if s == ERR_SAC_UNSUPPORTED_MODEL),
            "{tag}: run_detached_fresh_plan_preflight must refuse SAC, got {e2:?}"
        );
        let e3 = detached_fresh_ema_need(
            path, Device::Cpu, None, false, ema_fp, &TrainingCheckpointSchedule::Sac,
            1, false, false, (16, 16), Some(&big_facts),
        )
        .unwrap_err();
        assert!(
            matches!(e3, Error::Unsupported(ref s) if s == ERR_SAC_UNSUPPORTED_MODEL),
            "{tag}: detached_fresh_ema_need must refuse SAC, got {e3:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn sac_detached_gguf_bills_resident_untied_embed() {
    let root = fresh_tmp_dir("sac_gguf_res_embed");
    let gguf_path = root.join("untied_qwen3.gguf");
    // Untied F32 embedding (4096 * 64 * 4 = 1 MiB) + separate output.weight (1 MiB).
    write_mixed_gguf_qwen3(&gguf_path, 4096, true, false);

    // Pick injected GPU Facts tight enough that Auto placement triggers `offload_embed = true`
    // and subtracts the untied embedding, while forced resident placement retains all bytes.
    let tight_auto_facts = Facts {
        gpu: "Test-GPU".into(),
        recommended_working_set: 1536 << 10, // 1.5 MiB (< ~2.3 MiB resident)
        physical_memory: Some(64u64 << 30),
        wired_limit_mb: Some(1),
        wired_limit_bytes: Some(1536 << 10),
        reclaimable_bytes: Some(64u64 << 30),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    };

    let maps_before = crate::weight_file_mappings_created();
    let (auto_plan, auto_pl) =
        GgufHeaderPlan::inspect_default_placement(&gguf_path, Device::Gpu, &tight_auto_facts).unwrap();
    assert!(
        auto_pl.offload_embed,
        "fixture facts must trigger Auto host embedding offload (resident={}, embed_offload={})",
        auto_pl.metal_weight_bytes,
        auto_pl.offload_embed
    );
    let (res_plan, res_pl) =
        GgufHeaderPlan::inspect_resident_placement(&gguf_path, Device::Gpu, &tight_auto_facts).unwrap();
    assert!(!res_pl.offload_embed, "forced resident placement must never offload untied embedding");
    let auto_bytes = planned_gguf_training_weight_bytes(&auto_plan, &auto_pl);
    let resident_bytes = planned_gguf_training_weight_bytes(&res_plan, &res_pl);
    assert!(
        resident_bytes > auto_bytes,
        "resident GGUF bytes ({resident_bytes}) must exceed Auto-offloaded bytes ({auto_bytes})"
    );

    // Check fresh and resumed SAC detached billing for BOTH LoRA (`is_dpo = false`) and DPO (`is_dpo = true`).
    let st = dummy_sac_state(1);
    for is_dpo in [false, true] {
        let fresh_need = detached_phase_b_need(
            &gguf_path,
            Device::Gpu,
            None,
            false,
            1024,
            0,
            0,
            None,
            None,
            &TrainingCheckpointSchedule::Sac,
            1,
            is_dpo,
            false,
            (16, 16),
            Some(&tight_auto_facts),
        )
        .unwrap();
        assert_eq!(
            fresh_need.base_weight_bytes, resident_bytes,
            "is_dpo={is_dpo}: fresh detached SAC must bill full resident untied embedding bytes"
        );
        // Verify public fresh & resume preflight entry points refuse when budget sits strictly
        // between Auto-offloaded bytes and full resident bytes!
        let mid_budget = auto_bytes + (resident_bytes - auto_bytes) / 2;
        let mid_facts = Facts {
            recommended_working_set: mid_budget,
            wired_limit_bytes: Some(mid_budget),
            ..tight_auto_facts.clone()
        };
        let fresh_err = run_detached_fresh_plan_preflight(
            &gguf_path,
            Device::Gpu,
            None,
            false,
            1024,
            None,
            &TrainingCheckpointSchedule::Sac,
            1,
            is_dpo,
            false,
            (16, 16),
            &mid_facts,
            false,
        )
        .unwrap_err();
        assert!(
            matches!(fresh_err, Error::Unsupported(_)),
            "is_dpo={is_dpo}: fresh SAC preflight must refuse at intermediate budget, got {fresh_err:?}"
        );
        let resume_err = run_detached_resume_preflight_with_base_weights(
            &gguf_path,
            Device::Gpu,
            None,
            false,
            &st,
            0,
            is_dpo,
            false,
            (16, 16),
            &mid_facts,
            false,
        )
        .unwrap_err();
        assert!(
            matches!(resume_err, Error::Unsupported(_)),
            "is_dpo={is_dpo}: resumed SAC preflight must refuse at intermediate budget, got {resume_err:?}"
        );
    }

    assert_eq!(
        crate::weight_file_mappings_created(),
        maps_before,
        "detached SAC GGUF resident billing MUST create 0 weight file mappings"
    );

    let _ = std::fs::remove_dir_all(&root);
}
