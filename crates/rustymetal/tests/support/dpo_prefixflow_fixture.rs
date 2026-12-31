//! Small BF16 GQA checkpoint shared by the Exact parity and allocation tests.

use reference::rng::Rng;
use rustymetal::dpo::{PreferenceBatch, PreferencePair};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, Device, Dtype, Error, Result, json};
use std::collections::HashMap;

pub const LAYERS: usize = 3;
pub const VOCAB: usize = 64;

pub fn model(dev: Device, dropout: f64, saved: &[&str]) -> Result<(LlamaModel, String)> {
    model_with_family(dev, "qwen3", dropout, saved)
}

pub fn model_with_family(
    dev: Device,
    model_type: &str,
    dropout: f64,
    saved: &[&str],
) -> Result<(LlamaModel, String)> {
    let (architecture, tied, qk_norm) = match model_type {
        "llama" => ("LlamaForCausalLM", true, false),
        "qwen2" => ("Qwen2ForCausalLM", false, false),
        "qwen3" => ("Qwen3ForCausalLM", false, true),
        _ => {
            return Err(Error::Internal(format!(
                "fixture: unknown model type {model_type}"
            )));
        }
    };
    let (d, hd, f) = (32, 8, 48);
    let config = json::parse(&format!(
        r#"{{"architectures":["{architecture}"],"model_type":"{model_type}","hidden_size":{d},
        "num_hidden_layers":{LAYERS},"num_attention_heads":4,"num_key_value_heads":2,"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{VOCAB},"rms_norm_eps":1e-6,"tie_word_embeddings":{tied},
        "rope_theta":10000.0}}"#
    ))?;
    let family = config
        .get("model_type")
        .and_then(json::Json::as_str)
        .ok_or_else(|| Error::Internal("fixture: no model type".into()))?;
    let mut rng = Rng::new(0x4855_9813);
    let mut weights = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| -> Result<()> {
        let vals: Vec<f32> = (0..shape.iter().product())
            .map(|_| center + rng.uniform(-scale, scale))
            .collect();
        let weight = Array::from_slice(&vals, shape, dev)?.try_astype(Dtype::BF16)?;
        rustymetal::eval(&[&weight])?;
        weights.insert(name, weight);
        Ok(())
    };
    put("model.embed_tokens.weight".into(), &[VOCAB, d], 0.7, 0.0)?;
    for i in 0..LAYERS {
        let layer = format!("model.layers.{i}");
        for (proj, n, bias) in [
            ("q_proj", d, Some(0.18)),
            ("k_proj", 2 * hd, Some(-0.20)),
            ("v_proj", 2 * hd, Some(0.13)),
            ("o_proj", d, None),
        ] {
            put(
                format!("{layer}.self_attn.{proj}.weight"),
                &[n, d],
                0.22,
                0.0,
            )?;
            if family == "qwen2"
                && let Some(center) = bias
            {
                put(format!("{layer}.self_attn.{proj}.bias"), &[n], 0.04, center)?;
            }
        }
        if qk_norm {
            for norm in ["q_norm", "k_norm"] {
                put(format!("{layer}.self_attn.{norm}.weight"), &[hd], 0.65, 1.0)?;
            }
        }
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            put(format!("{layer}.{norm}.weight"), &[d], 0.25, 1.0)?;
        }
        for proj in ["gate_proj", "up_proj"] {
            put(format!("{layer}.mlp.{proj}.weight"), &[f, d], 0.24, 0.0)?;
        }
        put(format!("{layer}.mlp.down_proj.weight"), &[d, f], 0.22, 0.0)?;
    }
    put("model.norm.weight".into(), &[d], 0.3, 1.0)?;
    if !tied {
        put("lm_head.weight".into(), &[VOCAB, d], 0.35, 0.0)?;
    }
    let mut model = LlamaModel::from_weights(
        Config::from_json(&config)?,
        &Weights::from_arrays(weights),
        dev,
    )?;
    let adapter = LoraAdapter::new(
        &model,
        LoraConfig {
            r: 2,
            seed: 4815,
            alpha: 4.0,
            dropout,
            modules_to_save: saved.iter().map(|&kind| kind.to_owned()).collect(),
            ..LoraConfig::all_linear()
        },
    )?;
    adapter.install_into(&mut model)?;
    let mut adapter = model
        .adapter
        .take()
        .ok_or_else(|| Error::Internal("fixture: adapter was not installed".into()))?;
    let params = adapter
        .params()
        .into_iter()
        .zip(adapter.param_names())
        .map(|(p, name)| {
            if name.contains(".lora_B.") {
                let data: Vec<f32> = (0..p.size())
                    .map(|i| rng.uniform(-0.15, 0.15) * if i % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                Array::from_slice(&data, p.shape(), dev)
            } else {
                Ok(p)
            }
        })
        .collect::<Result<_>>()?;
    adapter.set_params_into(params, &mut model)?;
    model.adapter = Some(adapter);
    Ok((model, family.to_owned()))
}

pub fn pair(prompt: usize, chosen_width: usize, rejected_width: usize) -> Result<PreferencePair> {
    let mut rng = Rng::new(57);
    let mut tokens = |n| {
        (0..n)
            .map(|_| (rng.next_u64() % VOCAB as u64) as u32)
            .collect::<Vec<_>>()
    };
    let prefix = tokens(prompt);
    let [chosen, rejected] = [chosen_width, rejected_width].map(|w| {
        prefix
            .iter()
            .copied()
            .chain(tokens(w + 1 - prompt))
            .collect()
    });
    PreferencePair::new(prompt, chosen, rejected)
}

pub fn batch(prompt: usize, chosen_width: usize, rejected_width: usize) -> Result<PreferenceBatch> {
    PreferenceBatch::single(pair(prompt, chosen_width, rejected_width)?)
}
