use super::{
    DpoMemoryMode, ScheduleTrainShape, TrainingMemorySpec, attn_vjp_scratch_bytes,
    chunked_logit_bytes, estimate_exact_activations_and_logits, layer_live_tape_bytes,
    sac_layer_floor_saved_bytes, sac_layer_saved_bytes, sac_layer_saved_bytes_mixed,
    single_side_exact_activation_bytes,
};
use crate::nn::{Config, LlamaModel, SelectiveLayerGeometry, TrainingCheckpointSchedule, Weights};
use crate::{Array, Device, Dtype, json};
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
    let m = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev).expect("model");
    let loaded_spec = TrainingMemorySpec::from_model(&m).expect("spec");
    assert_eq!(loaded_spec, spec);
}
