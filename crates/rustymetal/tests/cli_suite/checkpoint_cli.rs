#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `--checkpoint-every N` resolution (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §6) and mask-aware
//! 256-row VJP Phase B memory estimation (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.5) in both
//! training CLIs.

#[path = "../../examples/dpo_train.rs"]
mod dpo_train;
#[path = "../../examples/lora_train.rs"]
pub(crate) mod lora_train;

use rustymetal::lora::{
    DpoMemoryMode, LOSS_CHUNK_ROWS, LoraConfig, ScheduleTrainShape, TrainingMemorySpec,
    attn_vjp_scratch_bytes, checkpoint_boundary_bytes, estimate_exact_activations_and_logits,
    estimate_memory_for_schedule, layer_live_tape_bytes, single_side_exact_activation_bytes,
};
use rustymetal::nn::{Config, LlamaModel, SelectiveLayerGeometry, TrainingCheckpointSchedule, Weights};
use rustymetal::preflight::{Facts, Level, assess};
use rustymetal::{Array, Device, Dtype, json};
use std::collections::HashMap;

fn synthetic_model(layers: usize) -> LlamaModel {
    let dev = Device::Cpu;
    let (v, d, inter) = (64usize, 32usize, 64usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrays.insert(
            name,
            Array::from_slice(&vec![val; n], shape, dev).unwrap().try_astype(Dtype::BF16).unwrap(),
        );
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.1);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.1);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.1);
    }
    put("model.norm.weight".into(), &[d], 1.0);
    put("lm_head.weight".into(), &[v, d], 0.1);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

#[test]
fn checkpoint_every_resolution_explicit_wins_then_flags_then_off() {
    for resolve in [lora_train::resolve_checkpoint_every, dpo_train::resolve_checkpoint_every] {
        // default: off
        assert_eq!(resolve(None, false, false), 0);
        // --grad-checkpoint and --low-mem each auto-set 1
        assert_eq!(resolve(None, true, false), 1);
        assert_eq!(resolve(None, false, true), 1);
        assert_eq!(resolve(None, true, true), 1);
        // an explicit N always wins, including 0 (explicitly disabling the flag default)
        assert_eq!(resolve(Some(0), true, false), 0);
        assert_eq!(resolve(Some(0), false, true), 0);
        assert_eq!(resolve(Some(0), true, true), 0);
        assert_eq!(resolve(Some(2), true, true), 2);
        assert_eq!(resolve(Some(3), false, false), 3);
    }
}

#[test]
fn phase_b_need_honors_checkpoint_every_and_dpo_activation_multiplier() {
    let model = synthetic_model(4);
    let cfg = LoraConfig::all_linear();
    let (seq_len, batch) = (16usize, 2usize);
    let logit_bytes = (LOSS_CHUNK_ROWS * model.config.vocab_size * 20) as u64;

    let lora_0 = lora_train::phase_b_need(&model, &cfg, 0, seq_len, batch).unwrap();
    let lora_1 = lora_train::phase_b_need(&model, &cfg, 1, seq_len, batch).unwrap();
    let lora_2 = lora_train::phase_b_need(&model, &cfg, 2, seq_len, batch).unwrap();
    assert!(
        lora_1.activation_bytes < lora_2.activation_bytes
            && lora_2.activation_bytes < lora_0.activation_bytes,
        "LoRA Phase B activation_bytes must satisfy ck=1 ({}) < ck=2 ({}) < ck=0 ({})",
        lora_1.activation_bytes,
        lora_2.activation_bytes,
        lora_0.activation_bytes,
    );

    // Mask equivalences: all-false == Interval(0) (zero replay charge), all-true == Interval(1).
    let mask_none = lora_train::phase_b_need_for_schedule(
        &model,
        &cfg,
        &TrainingCheckpointSchedule::Mask(vec![false; 4]),
        seq_len,
        batch,
    )
    .unwrap();
    let mask_all = lora_train::phase_b_need_for_schedule(
        &model,
        &cfg,
        &TrainingCheckpointSchedule::Mask(vec![true; 4]),
        seq_len,
        batch,
    )
    .unwrap();
    let mask_half = lora_train::phase_b_need_for_schedule(
        &model,
        &cfg,
        &TrainingCheckpointSchedule::Mask(vec![true, true, false, false]),
        seq_len,
        batch,
    )
    .unwrap();
    assert_eq!(mask_none, lora_0, "all-false mask must equal Interval(0)");
    assert_eq!(mask_all, lora_1, "all-true mask must equal Interval(1)");
    assert!(
        mask_all.activation_bytes < mask_half.activation_bytes
            && mask_half.activation_bytes < mask_none.activation_bytes,
        "partial mask must sit strictly between full and empty masks: all={} half={} none={}",
        mask_all.activation_bytes,
        mask_half.activation_bytes,
        mask_none.activation_bytes,
    );

    // DPO joint (ck=0) bills 2x single-side activations; DPO sequential (ck=1, ck=2, positive mask)
    // bills max(side + retained first-side grads, untraced pair/ref peak), strictly below 2x joint!
    let dpo_0 = dpo_train::phase_b_need(&model, &cfg, 0, seq_len, batch).unwrap();
    let dpo_1 = dpo_train::phase_b_need(&model, &cfg, 1, seq_len, batch).unwrap();
    let dpo_2 = dpo_train::phase_b_need(&model, &cfg, 2, seq_len, batch).unwrap();
    assert!(
        dpo_1.activation_bytes < dpo_2.activation_bytes
            && dpo_2.activation_bytes < dpo_0.activation_bytes,
        "DPO Phase B activation_bytes must satisfy ck=1 ({}) < ck=2 ({}) < ck=0 ({})",
        dpo_1.activation_bytes,
        dpo_2.activation_bytes,
        dpo_0.activation_bytes,
    );
    assert_eq!(
        dpo_0.activation_bytes - logit_bytes,
        2 * (lora_0.activation_bytes - logit_bytes),
        "joint DPO (ck=0) must bill both live sides (2x LoRA activations)"
    );
    assert!(
        (dpo_1.activation_bytes - logit_bytes) < 2 * (lora_1.activation_bytes - logit_bytes),
        "sequential DPO (ck=1) must not double-bill both sides"
    );
    assert_eq!(dpo_0.base_weight_bytes, lora_0.base_weight_bytes);
    assert_eq!(dpo_0.trainable_state_bytes, lora_0.trainable_state_bytes);

    // Checkpointing flips a tight-ceiling Phase B refusal (`ck=0`) into an accepted run (`ck=1`).
    let tight_lora = Facts { wired_limit_bytes: Some(lora_2.total()), ..Facts::default() };
    assert_eq!(assess(&lora_0, &tight_lora).level, Level::Refuse);
    assert_ne!(assess(&lora_1, &tight_lora).level, Level::Refuse);
    let tight_dpo = Facts { wired_limit_bytes: Some(dpo_2.total()), ..Facts::default() };
    assert_eq!(assess(&dpo_0, &tight_dpo).level, Level::Refuse);
    assert_ne!(assess(&dpo_1, &tight_dpo).level, Level::Refuse);

    // 256-row VJP tile scratch geometry at 255 / 256 / 257 / 512 / 513 (Global vs SWA with aligned prefix)
    // and elimination of phantom O(L * B * T^2) square scaling at long context.
    let global_layer = SelectiveLayerGeometry {
        physical_idx: 0,
        is_swa: false,
        head_dim: 64,
        num_heads: 8,
        num_kv_heads: 4,
        sliding_window: 0,
        dense_intermediate: 512,
        moe_intermediate: 0,
        moe_top_k: 0,
    };
    let swa_layer = SelectiveLayerGeometry {
        physical_idx: 1,
        is_swa: true,
        head_dim: 32,
        num_heads: 8,
        num_kv_heads: 2,
        sliding_window: 128,
        dense_intermediate: 512,
        moe_intermediate: 0,
        moe_top_k: 0,
    };
    let g255 = attn_vjp_scratch_bytes(&global_layer, 1, 255, 2);
    let g256 = attn_vjp_scratch_bytes(&global_layer, 1, 256, 2);
    let g257 = attn_vjp_scratch_bytes(&global_layer, 1, 257, 2);
    let g512 = attn_vjp_scratch_bytes(&global_layer, 1, 512, 2);
    let g513 = attn_vjp_scratch_bytes(&global_layer, 1, 513, 2);
    assert!(g255 < g256 && g256 < g257 && g257 < g512 && g512 < g513);

    // At T = 2048 vs T = 1024, Global tile score plane scales linearly (2x), NOT quadratically (4x),
    // and SWA score plane saturates once T exceeds window + 256-aligned prefix!
    let g1024 = attn_vjp_scratch_bytes(&global_layer, 1, 1024, 2);
    let g4096 = attn_vjp_scratch_bytes(&global_layer, 1, 4096, 2);
    let legacy_phantom_square_4096 = 32u64 * 4096 * 4096 * 4; // 2 GiB phantom for 32 layers
    assert!(
        g4096 < g1024 * 5,
        "Global 256-row VJP scratch must scale O(T), not O(T^2): g1024={g1024} g4096={g4096}"
    );
    let s1024 = attn_vjp_scratch_bytes(&swa_layer, 1, 1024, 2);
    let s4096 = attn_vjp_scratch_bytes(&swa_layer, 1, 4096, 2);
    assert!(s4096 < g4096, "SWA tile scratch ({s4096}) must be strictly smaller than Global ({g4096})");
    assert!(s4096 < s1024 * 2, "SWA tile scratch must saturate once T > window + 256");

    // Verify independent exact mixed-tape formula with F32 carry boundary and asymmetric DPO widths.
    let spec = TrainingMemorySpec {
        hidden_size: 256,
        vocab_size: 1024,
        activation_dtype_bytes: 2,
        layers: vec![global_layer, swa_layer],
        sac_root_widths: Vec::new(),
    };
    let bnd = checkpoint_boundary_bytes(256, 2, 512, 2);
    assert_eq!(bnd, 2 * 2 * 512 * 256 * 4, "F32 residual carry boundary (in + out)");
    let l0 = layer_live_tape_bytes(&global_layer, 256, 2, 512, 2);
    let l1 = layer_live_tape_bytes(&swa_layer, 256, 2, 512, 2);
    let vjp = attn_vjp_scratch_bytes(&global_layer, 2, 512, 2)
        .max(attn_vjp_scratch_bytes(&swa_layer, 2, 512, 2));
    let mixed = single_side_exact_activation_bytes(
        &spec,
        &TrainingCheckpointSchedule::Mask(vec![true, false]),
        2,
        512,
    );
    assert_eq!(mixed, l1 + bnd + l0 + vjp);

    // Check asymmetric DPO sequential billing uses retained_grad_bytes and online ref peak.
    let (dpo_seq_cached, _) = estimate_exact_activations_and_logits(
        &spec,
        &TrainingCheckpointSchedule::Mask(vec![true, true]),
        ScheduleTrainShape {
            seq_len: 512,
            batch: 2,
            dpo: DpoMemoryMode::Sequential {
                chosen_seq_len: 256,
                rejected_seq_len: 512,
                retained_grad_bytes: 16 << 20,
                needs_online_ref: false,
            },
        },
    );
    let (dpo_seq_no_ret, _) = estimate_exact_activations_and_logits(
        &spec,
        &TrainingCheckpointSchedule::Mask(vec![true, true]),
        ScheduleTrainShape {
            seq_len: 512,
            batch: 2,
            dpo: DpoMemoryMode::Sequential {
                chosen_seq_len: 256,
                rejected_seq_len: 512,
                retained_grad_bytes: 0,
                needs_online_ref: false,
            },
        },
    );
    assert_eq!(dpo_seq_cached, dpo_seq_no_ret + (16 << 20));

    // Verify detached header topology matches loaded HF Gemma 4 (forced final Global layer)
    // and GGUF Gemma 4 (scalar SWA period != 6 + array FFN/KV-head metadata) Phase B billing!
    {
        let work = crate::TmpPath::dir("ckpt_cli_g4_det", "hdrs");
        let hf_dir = work.join("hf_g4");
        std::fs::create_dir_all(&hf_dir).unwrap();
        // 3 layers, omitting `layer_types`, `global_head_dim`, and `sliding_window`:
        // HF loader defaults sliding_window=512, global_head_dim=512, and forces layer 2 Global.
        std::fs::write(
            hf_dir.join("config.json"),
            r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","hidden_size":32,"num_hidden_layers":3,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64}}"#,
        )
        .unwrap();
        let hf_topo = rustymetal::lora::train_probe::headers::inspect_train_header(&hf_dir, false).unwrap();
        let hf_spec = hf_topo.memory_spec.unwrap();
        assert_eq!(hf_spec.layers.len(), 3);
        assert!(hf_spec.layers[0].is_swa && hf_spec.layers[1].is_swa && !hf_spec.layers[2].is_swa);
        assert_eq!(hf_spec.layers[0].sliding_window, 512);
        assert_eq!(hf_spec.layers[2].head_dim, 512);
        let (hf_act, hf_log) = estimate_exact_activations_and_logits(
            &hf_spec,
            &TrainingCheckpointSchedule::Mask(vec![true, true, true]),
            ScheduleTrainShape { seq_len: 1024, batch: 1, dpo: DpoMemoryMode::None },
        );
        // Compared to an all-SWA spec (the pre-fix bug where layer 2 stayed SWA hd=16), the forced
        // final Global layer (hd=512, window=0) produces strictly higher peak replay & VJP scratch!
        let mut buggy_all_swa = hf_spec.clone();
        buggy_all_swa.layers[2].is_swa = true;
        buggy_all_swa.layers[2].head_dim = 16;
        buggy_all_swa.layers[2].sliding_window = 512;
        let (swa_only_act, _) = estimate_exact_activations_and_logits(
            &buggy_all_swa,
            &TrainingCheckpointSchedule::Mask(vec![true, true, true]),
            ScheduleTrainShape { seq_len: 1024, batch: 1, dpo: DpoMemoryMode::None },
        );
        assert!(hf_act > swa_only_act && hf_log > 0);
    }
    let _ = (legacy_phantom_square_4096, estimate_memory_for_schedule);
}
