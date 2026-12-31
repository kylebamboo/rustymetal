use super::super::sac_memory::{
    SacLayerRootWidths, sac_layer_floor_saved_bytes, sac_layer_saved_bytes,
    sac_layer_saved_bytes_mixed,
};
use super::{
    DpoMemoryMode, ScheduleTrainShape, TrainingMemorySpec, attn_vjp_scratch_bytes,
    chunked_logit_bytes, estimate_exact_activations_and_logits, layer_live_tape_bytes,
    single_side_exact_activation_bytes,
};
use crate::lora::{LoraConfig, estimate_memory_for_schedule};
use crate::nn::{
    Config, LlamaModel, SacDecoderFamily, SelectiveLayerGeometry, TrainingCheckpointSchedule,
    Weights,
};
use crate::preflight::{Facts, run_with_facts};
use crate::{Array, Device, Dtype, Error, json};
use std::collections::HashMap;

fn make_layer(
    idx: usize,
    is_swa: bool,
    window: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    dense_intermediate: usize,
) -> SelectiveLayerGeometry {
    SelectiveLayerGeometry {
        physical_idx: idx,
        is_swa,
        head_dim,
        num_heads,
        num_kv_heads,
        sliding_window: if is_swa { window } else { 0 },
        dense_intermediate,
        moe_intermediate: 0,
        moe_top_k: 0,
    }
}

#[test]
fn sac_phase_b_bills_saved_primals_and_one_replay() {
    let b = 2usize;
    let act_dt = 2usize; // BF16

    // 1. Width ordering cases: D < D_q (0 excess), D == D_q (0 excess), D > D_q (positive excess).
    for (label, d, hq, hkv, hd, inter, expect_excess_per_tok) in [
        ("D < D_q (Qwen3-style)", 2048usize, 32usize, 8usize, 128usize, 6144usize, 0u64),
        ("D == D_q (Llama-style)", 4096, 32, 8, 128, 11008, 0),
        ("D > D_q (narrow Q)", 4096, 16, 4, 128, 8192, 4096 - 2048),
    ] {
        let layer = make_layer(0, false, 0, hq, hkv, hd, inter);
        for s in [255usize, 256, 257, 600] {
            let floor = sac_layer_floor_saved_bytes(&layer, d, b, s, act_dt);
            let want_floor = (b * s) as u64
                * (2 * d + 2 * hq * hd + 2 * hkv * hd + 2 * inter) as u64
                * act_dt as u64;
            assert_eq!(floor, want_floor, "{label} S={s}: floor mismatch");

            let saved = sac_layer_saved_bytes(&layer, d, b, s, act_dt);
            let want_excess = (b * s) as u64 * expect_excess_per_tok * act_dt as u64;
            assert_eq!(saved, floor + want_excess, "{label} S={s}: saved mismatch");

            // Multi-layer spec (L = 4) must sum saved primals across all L layers + 1 singleton
            // replay workspace + 1 max attention VJP scratch (zero double-counting).
            let layers = (0..4)
                .map(|i| make_layer(i, false, 0, hq, hkv, hd, inter))
                .collect::<Vec<_>>();
            let spec = TrainingMemorySpec {
                hidden_size: d,
                vocab_size: 32_000,
                activation_dtype_bytes: act_dt,
                layers: layers.clone(),
                sac_root_widths: Vec::new(),
            };
            let got = single_side_exact_activation_bytes(&spec, &TrainingCheckpointSchedule::Sac, b, s);
            let replay = layer_live_tape_bytes(&layer, d, b, s, act_dt);
            let vjp = attn_vjp_scratch_bytes(&layer, b, s, act_dt);
            assert_eq!(
                got,
                4 * saved + replay + vjp,
                "{label} S={s}: single-side SAC bill mismatch"
            );
        }
    }

    // 2. SWA vs Global tile geometries at 255/256/257 and a later partial tile (600, window=128).
    let swa_layer = make_layer(0, true, 128, 8, 2, 64, 1024);
    let glo_layer = make_layer(0, false, 0, 8, 2, 64, 1024);
    for s in [255usize, 256, 257, 600] {
        let swa_vjp = attn_vjp_scratch_bytes(&swa_layer, 1, s, act_dt);
        let glo_vjp = attn_vjp_scratch_bytes(&glo_layer, 1, s, act_dt);
        if s == 600 {
            assert!(swa_vjp < glo_vjp, "SWA window=128 at S=600 must bill strictly less VJP scratch than Global");
        } else {
            assert!(swa_vjp <= glo_vjp);
        }
    }

    // 3. Mixed dtype with packed-view aliases (QKV fused F32 root counted once, BF16 x_in/O/gate_up/down).
    let layer = make_layer(0, false, 0, 4, 2, 32, 128);
    let d = 64usize;
    let d_q = 128usize;
    let d_kv = 64usize;
    let s = 32usize;
    // Distinct roots: x_in (BF16), fused QKV root (F32, views Q/K/V alias one root), O (BF16),
    // fused gate_up root (BF16), down (BF16).
    let distinct = [
        (d, 2usize),
        (d_q + 2 * d_kv, 4usize),
        (d, 2usize),
        (2 * 128, 2usize),
        (d, 2usize),
    ];
    let floor = sac_layer_floor_saved_bytes(&layer, d, 1, s, 2);
    let backing = (s as u64) * ((d * 2 + (d_q + 2 * d_kv) * 4 + d * 2 + 256 * 2 + d * 2) as u64);
    assert!(backing > floor);
    assert_eq!(
        sac_layer_saved_bytes_mixed(&layer, d, 1, s, 2, &distinct),
        backing,
        "mixed dtype distinct backing bytes must add only positive excess over floor"
    );

    // 4. LoRA vs DPO sequential side lifetimes (SAC forces sequential in DPO, charging max side
    //    plus retained first-side grads vs untraced pair/ref peak).
    let spec = TrainingMemorySpec {
        hidden_size: 64,
        vocab_size: 1024,
        activation_dtype_bytes: 2,
        layers: vec![make_layer(0, false, 0, 4, 2, 32, 128), make_layer(1, false, 0, 4, 2, 32, 128)],
        sac_root_widths: vec![SacLayerRootWidths::uniform(2); 2],
    };
    let (lora_act, lora_log) = estimate_exact_activations_and_logits(
        &spec,
        &TrainingCheckpointSchedule::Sac,
        ScheduleTrainShape { seq_len: 128, batch: 1, dpo: DpoMemoryMode::None },
    );
    assert_eq!(lora_log, chunked_logit_bytes(1024));
    let retained = 4096u64;
    let (dpo_act, dpo_log) = estimate_exact_activations_and_logits(
        &spec,
        &TrainingCheckpointSchedule::Sac,
        ScheduleTrainShape {
            seq_len: 128,
            batch: 1,
            dpo: DpoMemoryMode::Sequential {
                chosen_seq_len: 128,
                rejected_seq_len: 96,
                retained_grad_bytes: retained,
                needs_online_ref: true,
            },
        },
    );
    assert_eq!(dpo_log, lora_log);
    let w_side = single_side_exact_activation_bytes(&spec, &TrainingCheckpointSchedule::Sac, 1, 128);
    let l_side = single_side_exact_activation_bytes(&spec, &TrainingCheckpointSchedule::Sac, 1, 96);
    assert_eq!(lora_act, w_side);
    assert!(dpo_act >= w_side.max(l_side + retained));

    // 5. Loaded-model TrainingMemorySpec agrees exactly with header-constructed spec.
    let dev = Device::Cpu;
    let cfg_s = r#"{"model_type":"qwen3","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"intermediate_size":128,"vocab_size":1024,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
    let cfg = Config::from_json(&json::parse(cfg_s).expect("json")).expect("cfg");
    let mut map = HashMap::new();
    let mut put = |name: &str, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        map.insert(
            name.to_string(),
            Array::from_slice(&vec![val; n], shape, dev)
                .expect("arr")
                .try_astype(Dtype::BF16)
                .expect("bf16"),
        );
    };
    put("model.embed_tokens.weight", &[1024, 64], 0.1);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", 128, 64), ("k_proj", 64, 64), ("v_proj", 64, 64), ("o_proj", 64, 128)] {
            put(&format!("{p}.self_attn.{n}.weight"), &[o, k], 0.05);
        }
        put(&format!("{p}.self_attn.q_norm.weight"), &[32], 1.0);
        put(&format!("{p}.self_attn.k_norm.weight"), &[32], 1.0);
        put(&format!("{p}.input_layernorm.weight"), &[64], 1.0);
        put(&format!("{p}.post_attention_layernorm.weight"), &[64], 1.0);
        put(&format!("{p}.mlp.gate_proj.weight"), &[128, 64], 0.05);
        put(&format!("{p}.mlp.up_proj.weight"), &[128, 64], 0.05);
        put(&format!("{p}.mlp.down_proj.weight"), &[64, 128], 0.05);
    }
    put("model.norm.weight", &[64], 1.0);
    let m = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
        .expect("model")
        .with_sac_family(SacDecoderFamily::Qwen3);
    let loaded_spec = TrainingMemorySpec::from_model(&m).expect("spec");
    assert_eq!(loaded_spec, spec);

    // 6. Production loaded Phase B bills mixed-dtype packed F32 QKV roots (61,440 B/layer vs
    //    uniform BF16's 49,152 B/layer) and refuses at an intermediate budget between them.
    let mut mixed_map = HashMap::new();
    let mut put_dt = |name: &str, shape: &[usize], dt: Dtype, val: f32| {
        let n: usize = shape.iter().product();
        let a = Array::from_slice(&vec![val; n], shape, dev).expect("arr");
        mixed_map.insert(
            name.to_string(),
            if dt == Dtype::F32 { a } else { a.try_astype(dt).expect("cast") },
        );
    };
    put_dt("model.embed_tokens.weight", &[1024, 64], Dtype::BF16, 0.1);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        // Q/K/V stored in F32 (fused into one F32 QKV backing counted once); O/MLP in BF16.
        for (n, o, k) in [("q_proj", 128, 64), ("k_proj", 64, 64), ("v_proj", 64, 64)] {
            put_dt(&format!("{p}.self_attn.{n}.weight"), &[o, k], Dtype::F32, 0.05);
        }
        put_dt(&format!("{p}.self_attn.o_proj.weight"), &[64, 128], Dtype::BF16, 0.05);
        put_dt(&format!("{p}.self_attn.q_norm.weight"), &[32], Dtype::BF16, 1.0);
        put_dt(&format!("{p}.self_attn.k_norm.weight"), &[32], Dtype::BF16, 1.0);
        put_dt(&format!("{p}.input_layernorm.weight"), &[64], Dtype::BF16, 1.0);
        put_dt(&format!("{p}.post_attention_layernorm.weight"), &[64], Dtype::BF16, 1.0);
        put_dt(&format!("{p}.mlp.gate_proj.weight"), &[128, 64], Dtype::BF16, 0.05);
        put_dt(&format!("{p}.mlp.up_proj.weight"), &[128, 64], Dtype::BF16, 0.05);
        put_dt(&format!("{p}.mlp.down_proj.weight"), &[64, 128], Dtype::BF16, 0.05);
    }
    put_dt("model.norm.weight", &[64], Dtype::BF16, 1.0);
    let mixed_cfg = Config::from_json(&json::parse(cfg_s).expect("json")).expect("cfg");
    let m_mixed = LlamaModel::from_weights(mixed_cfg, &Weights::from_arrays(mixed_map), dev)
        .expect("mixed model")
        .with_sac_family(SacDecoderFamily::Qwen3);
    let mixed_spec = TrainingMemorySpec::from_model(&m_mixed).expect("mixed spec");
    assert_eq!(mixed_spec.sac_root_widths.len(), 2);
    assert_eq!(
        mixed_spec.sac_root_widths[0],
        SacLayerRootWidths { x_in_dt: 2, q_dt: 4, k_dt: 4, v_dt: 4, o_dt: 2, gate_dt: 2, up_dt: 2, down_dt: 2 }
    );
    let lcfg = LoraConfig { r: 4, alpha: 8.0, ..LoraConfig::all_linear() };
    let est_mixed = estimate_memory_for_schedule(
        &m_mixed,
        &lcfg,
        &TrainingCheckpointSchedule::Sac,
        ScheduleTrainShape { seq_len: 32, batch: 1, dpo: DpoMemoryMode::None },
    )
    .expect("est mixed");
    let est_unif = estimate_memory_for_schedule(
        &m,
        &lcfg,
        &TrainingCheckpointSchedule::Sac,
        ScheduleTrainShape { seq_len: 32, batch: 1, dpo: DpoMemoryMode::None },
    )
    .expect("est unif");
    let layer0 = make_layer(0, false, 0, 4, 2, 32, 128);
    let want_mixed_act = 2 * 61_440u64
        + layer_live_tape_bytes(&layer0, 64, 1, 32, 2)
        + attn_vjp_scratch_bytes(&layer0, 1, 32, 2);
    let want_unif_act = 2 * 49_152u64
        + layer_live_tape_bytes(&layer0, 64, 1, 32, 2)
        + attn_vjp_scratch_bytes(&layer0, 1, 32, 2);
    assert_eq!(est_mixed.activation_bytes, want_mixed_act, "loaded mixed SAC must bill 61,440 B/layer");
    assert_eq!(est_unif.activation_bytes, want_unif_act, "loaded uniform SAC must bill 49,152 B/layer");
    assert_eq!(est_mixed.activation_bytes - est_unif.activation_bytes, 2 * 12_288);

    // Intermediate budget strictly between the uniform undercount (need.total() - 24_576) and the
    // true mixed total (need.total()): production preflight must refuse!
    let mut need_mixed = est_mixed.to_preflight_need();
    need_mixed.pool_bytes = 0;
    let total_mixed = need_mixed.total();
    let total_undercount = total_mixed - 2 * 12_288;
    let mid_budget = total_undercount + 12_288;
    let tight_facts = Facts {
        gpu: "Test-GPU".into(),
        recommended_working_set: mid_budget,
        physical_memory: Some(mid_budget.saturating_mul(2)),
        wired_limit_mb: Some(mid_budget >> 20),
        wired_limit_bytes: Some(mid_budget),
        reclaimable_bytes: Some(mid_budget.saturating_mul(2)),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    };
    let err = run_with_facts(&need_mixed, &tight_facts, false, false).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(_)),
        "intermediate budget between uniform undercount and mixed SAC total must refuse, got {err:?}"
    );
    let mut need_undercount = need_mixed;
    need_undercount.activation_bytes -= 2 * 12_288;
    run_with_facts(&need_undercount, &tight_facts, false, false)
        .expect("undercounted total would have passed at intermediate budget");
}
