use reference::{ops, rng::Rng};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, Result};
use std::collections::HashMap;

pub fn model(device: Device) -> Result<LlamaModel> {
    let config = Config::from_json(&rustymetal::json::parse(
        r#"{"model_type":"qwen3","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":16,"intermediate_size":64,"vocab_size":80,"rms_norm_eps":1e-6,"rope_theta":10000.0,"max_position_embeddings":2048,"tie_word_embeddings":false}"#,
    )?)?;
    let mut rng = Rng::new(0x50524d);
    let mut weights = HashMap::new();
    let mut add = |name: String, shape: &[usize], center: f32| -> Result<()> {
        let values: Vec<f32> = (0..shape.iter().product())
            .map(|_| ops::add(center, rng.uniform(-0.2, 0.2)))
            .collect();
        let array = Array::from_slice(&values, shape, device)?.try_astype(Dtype::BF16)?;
        weights.insert(name, array);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), &[80, 32], 0.0)?;
    add("model.norm.weight".into(), &[32], 1.0)?;
    add("lm_head.weight".into(), &[80, 32], 0.0)?;
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        for (name, output) in [
            ("q_proj", 32),
            ("k_proj", 16),
            ("v_proj", 16),
            ("o_proj", 32),
        ] {
            add(
                format!("{prefix}.self_attn.{name}.weight"),
                &[output, 32],
                0.0,
            )?;
        }
        for name in ["q_norm", "k_norm"] {
            add(format!("{prefix}.self_attn.{name}.weight"), &[16], 1.0)?;
        }
        for (name, output, input) in [
            ("gate_proj", 64, 32),
            ("up_proj", 64, 32),
            ("down_proj", 32, 64),
        ] {
            add(format!("{prefix}.mlp.{name}.weight"), &[output, input], 0.0)?;
        }
        add(format!("{prefix}.input_layernorm.weight"), &[32], 1.0)?;
        add(
            format!("{prefix}.post_attention_layernorm.weight"),
            &[32],
            1.0,
        )?;
    }
    LlamaModel::from_weights(config, &Weights::from_arrays(weights), device)
}

pub fn adapter(model: &LlamaModel, rank: usize, targets: &str, seed: u64) -> Result<LoraAdapter> {
    let config = LoraConfig {
        r: rank,
        alpha: 2.0,
        seed,
        target_modules: LoraConfig::parse_targets(targets)?,
        dropout: 0.2,
        ..LoraConfig::default()
    };
    let mut ad = LoraAdapter::new(model, config)?;
    let mut rng = Rng::new(seed);
    let params = ad
        .params()
        .iter()
        .map(|param| {
            let values: Vec<_> = (0..param.size())
                .map(|_| rng.uniform(-0.12, 0.12))
                .collect();
            Array::from_slice(&values, param.shape(), model.device)
        })
        .collect::<Result<_>>()?;
    ad.set_params(params)?;
    Ok(ad)
}
