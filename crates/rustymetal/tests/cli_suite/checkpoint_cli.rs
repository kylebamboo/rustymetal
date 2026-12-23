#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `--checkpoint-every N` resolution (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §6) in both training
//! CLIs: an explicit `--checkpoint-every N` (including `0`) always wins; otherwise
//! `--grad-checkpoint` or `--low-mem` auto-sets `1`; otherwise `0` (off).

#[path = "../../examples/dpo_train.rs"]
mod dpo_train;
#[path = "../../examples/lora_train.rs"]
mod lora_train;

use rustymetal::lora::{LOSS_CHUNK_ROWS, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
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

    // Need.activation_bytes = backward_activations + chunked_logits; DPO doubles the activation
    // term (chosen + rejected graphs) while keeping chunked_logits once.
    for (ck, lora, dpo) in [(0usize, &lora_0, &dpo_0), (1, &lora_1, &dpo_1), (2, &lora_2, &dpo_2)] {
        assert!(lora.activation_bytes > logit_bytes && dpo.activation_bytes > logit_bytes);
        assert_eq!(
            dpo.activation_bytes - logit_bytes,
            2 * (lora.activation_bytes - logit_bytes),
            "ck={ck}: DPO Phase B must preserve 2x activation multiplier over LoRA",
        );
        assert_eq!(dpo.base_weight_bytes, lora.base_weight_bytes);
        assert_eq!(dpo.trainable_state_bytes, lora.trainable_state_bytes);
    }

    // Checkpointing flips a tight-ceiling Phase B refusal (`ck=0`) into an accepted run (`ck=1`).
    let tight_lora = Facts { wired_limit_bytes: Some(lora_2.total()), ..Facts::default() };
    assert_eq!(assess(&lora_0, &tight_lora).level, Level::Refuse);
    assert_ne!(assess(&lora_1, &tight_lora).level, Level::Refuse);
    let tight_dpo = Facts { wired_limit_bytes: Some(dpo_2.total()), ..Facts::default() };
    assert_eq!(assess(&dpo_0, &tight_dpo).level, Level::Refuse);
    assert_ne!(assess(&dpo_1, &tight_dpo).level, Level::Refuse);
}
