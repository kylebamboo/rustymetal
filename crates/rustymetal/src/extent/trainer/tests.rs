use super::ExtentTrainGuard;
use crate::nn::{Config, LlamaModel, SacDecoderFamily, TrainingCheckpointSchedule, Weights};
use crate::{Array, Device, Dtype, Error, Result, json};
use std::collections::HashMap;

fn tiny_sac_model() -> LlamaModel {
    let dev = Device::Cpu;
    let cfg_s = r#"{"model_type":"llama","hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"vocab_size":32,"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true}"#;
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
    put("model.embed_tokens.weight", &[32, 16], 0.1);
    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(&format!("{p}.self_attn.{n}.weight"), &[16, 16], 0.05);
        }
        put(&format!("{p}.input_layernorm.weight"), &[16], 1.0);
        put(&format!("{p}.post_attention_layernorm.weight"), &[16], 1.0);
        put(&format!("{p}.mlp.gate_proj.weight"), &[32, 16], 0.05);
        put(&format!("{p}.mlp.up_proj.weight"), &[32, 16], 0.05);
        put(&format!("{p}.mlp.down_proj.weight"), &[16, 32], 0.05);
    }
    put("model.norm.weight", &[16], 1.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev)
        .expect("model")
        .with_sac_family(SacDecoderFamily::Llama)
}

#[test]
fn extent_restores_sac_on_step_error() {
    let mut m = tiny_sac_model();
    m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Sac)
        .expect("enable SAC");
    assert!(m.sac_enabled());

    // Simulate step failure inside the scoped extent guard: SAC must be cleared inside and
    // restored unconditionally on error exit.
    let res: Result<()> = {
        let guard = ExtentTrainGuard::enter(&mut m, 1);
        assert!(!guard.model.sac_enabled(), "extent scope must clear sac_enabled");
        assert_eq!(guard.model.checkpoint_every, 1);
        assert!(guard.model.checkpoint_mask().is_none());
        Err(Error::Internal("injected extent step failure".into()))
    };
    assert!(res.is_err());
    assert!(m.sac_enabled(), "ExtentTrainGuard must restore sac_enabled on error");
    assert_eq!(m.checkpoint_every, 0);
    assert!(m.checkpoint_mask().is_none());

    // Also verify normal success path restores SAC cleanly.
    {
        let guard = ExtentTrainGuard::enter(&mut m, 2);
        assert!(!guard.model.sac_enabled());
        assert_eq!(guard.model.checkpoint_every, 2);
    }
    assert!(m.sac_enabled(), "ExtentTrainGuard must restore sac_enabled on success");
    assert_eq!(m.checkpoint_every, 0);
}
