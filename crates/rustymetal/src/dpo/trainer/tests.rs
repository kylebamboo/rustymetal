#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::lora::{LoraAdapter, LoraConfig};
use crate::nn::{Config, Weights};
use crate::{Device, json};
use std::collections::HashMap;

fn tiny_model(dev: Device) -> Result<LlamaModel> {
    let (v, d, h, hd, f) = (32, 16, 2, 8, 32);
    let cfg_str = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},
        "num_hidden_layers":1,"num_attention_heads":{h},"num_key_value_heads":{h},"head_dim":{hd},
        "intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,
        "rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_str)?)?;
    let mut s = 12345u64;
    let mut arrays = HashMap::new();
    let mut put = |name: &str, shape: &[usize], scale: f32, center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                center + (((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32) * scale
            })
            .collect();
        arrays.insert(name.into(), Array::from_slice(&vals, shape, dev)?);
        Ok(())
    };
    put("model.embed_tokens.weight", &[v, d], 0.4, 0.0)?;
    for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        put(&format!("model.layers.0.self_attn.{n}.weight"), &[d, d], 0.2, 0.0)?;
    }
    put("model.layers.0.self_attn.q_norm.weight", &[hd], 0.1, 1.0)?;
    put("model.layers.0.self_attn.k_norm.weight", &[hd], 0.1, 1.0)?;
    put("model.layers.0.input_layernorm.weight", &[d], 0.1, 1.0)?;
    put("model.layers.0.post_attention_layernorm.weight", &[d], 0.1, 1.0)?;
    put("model.layers.0.mlp.gate_proj.weight", &[f, d], 0.2, 0.0)?;
    put("model.layers.0.mlp.up_proj.weight", &[f, d], 0.2, 0.0)?;
    put("model.layers.0.mlp.down_proj.weight", &[d, f], 0.2, 0.0)?;
    put("model.norm.weight", &[d], 0.1, 1.0)?;
    put("lm_head.weight", &[v, d], 0.3, 0.0)?;
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev)
}

type Snap = (Vec<Vec<u32>>, Vec<u32>, Vec<Vec<u32>>, Vec<Vec<u32>>, u32, u32);

fn snapshot(m: &LlamaModel, tr: &DpoTrainer) -> Result<Snap> {
    let ad = m.adapter.as_ref().ok_or_else(|| Error::Internal("missing adapter".into()))?;
    let ad_bits: Vec<Vec<u32>> = ad.params().iter().map(Array::to_bits).collect::<Result<_>>()?;
    let saved_bits = m.layers[0].input_norm.weight.to_bits()?;
    let (ms, vs) = tr.adamw().unwrap().moments();
    let m_bits: Vec<Vec<u32>> = ms.iter().map(Array::to_bits).collect::<Result<_>>()?;
    let v_bits: Vec<Vec<u32>> = vs.iter().map(Array::to_bits).collect::<Result<_>>()?;
    Ok((ad_bits, saved_bits, m_bits, v_bits, tr.optimizer().steps(), tr.dropout_step))
}

fn assert_dpo_refusal(res: Result<DpoStepStats>, label: &str) {
    match res {
        Err(Error::Internal(msg)) => assert!(
            msg.starts_with("dpo_train: non-finite loss or grad_norm (loss="),
            "{label}: unexpected message: {msg}"
        ),
        other => panic!("{label}: expected Error::Internal, got {other:?}"),
    }
}

#[test]
fn dpo_trainer_refuses_nonfinite_proposed_lora_norm_with_rollback() -> Result<()> {
    let mut model = tiny_model(Device::Cpu)?;
    model.adapter = Some(LoraAdapter::new(&model, LoraConfig { r: 2, ..Default::default() })?);
    let mut trainer = DpoTrainer::new(&model, DpoConfig::default(), 1e20, 0.0)?;
    let before = snapshot(&model, &trainer)?;
    let t = trainable(&model)?;
    let loss = Array::scalar(1.5, model.device)?;
    let grad = Array::scalar(0.1, model.device)?;
    let grads = t.masters.iter().map(|p| grad.try_broadcast_to(p.shape())).collect::<Result<Vec<_>>>()?;
    let rewards = RewardStats { rw_mean: 0.0, rl_mean: 0.0, reward_acc: 0.5, pairs: 1 };
    let err = trainer.update(&mut model, &t, &loss, &grads, rewards).unwrap_err();
    assert!(matches!(err, Error::Internal(msg) if msg.starts_with("non-finite max_lora_frob")));
    assert_eq!(snapshot(&model, &trainer)?, before);
    Ok(())
}

#[test]
fn dpo_trainer_refuses_non_finite_loss_or_grad_norm_with_bitwise_rollback() -> Result<()> {
    let pair = PreferencePair::new(3, vec![1, 2, 3, 4, 5, 6], vec![1, 2, 3, 7, 8, 9])?;
    let batch = PreferenceBatch::single(pair.clone())?;
    for dev in [Device::Cpu, Device::Gpu] {
        let mut m = tiny_model(dev)?;
        let lcfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            seed: 7,
            modules_to_save: vec!["input_layernorm".into()],
            ..LoraConfig::default()
        };
        m.adapter = Some(LoraAdapter::new(&m, lcfg)?);
        let mut tr = DpoTrainer::new(&m, DpoConfig::simpo(2.0, 0.5), 1e-2, 0.01)?;
        let st0 = tr.step_pair(&mut m, pair.clone())?;
        assert!(st0.loss.is_finite() && st0.grad_norm.is_finite());
        assert_eq!((tr.optimizer().steps(), tr.dropout_step), (1, 1));
        let before = snapshot(&m, &tr)?;

        let t = trainable(&m)?;
        for (l_val, g_val) in [(1.5_f32, f32::NAN), (1.5, f32::INFINITY), (f32::NAN, 0.1), (f32::INFINITY, 0.1)] {
            let l_arr = Array::scalar(l_val, dev)?;
            let grads: Vec<Array> = t
                .masters
                .iter()
                .map(|p| Array::scalar(g_val, dev)?.try_broadcast_to(p.shape())?.try_contiguous())
                .collect::<Result<_>>()?;
            let rs = RewardStats { rw_mean: 0.0, rl_mean: 0.0, reward_acc: 0.5, pairs: 1 };
            assert_dpo_refusal(tr.update(&mut m, &t, &l_arr, &grads, rs), "direct update");
            assert_eq!(snapshot(&m, &tr)?, before, "{dev:?}: direct update mutated state");
        }

        let n_d = m.norm.weight.size();
        m.norm.weight = Array::from_slice(&vec![f32::NAN; n_d], &[n_d], dev)?;

        assert_dpo_refusal(tr.step_pair(&mut m, pair.clone()), "step_pair");
        assert_eq!(snapshot(&m, &tr)?, before);
        assert!(tr.accum.is_none());

        assert_dpo_refusal(tr.step_batch(&mut m, &batch), "step_batch");
        assert_eq!(snapshot(&m, &tr)?, before);
        assert!(tr.accum.is_none());

        tr.accumulate(&mut m, &batch)?;
        assert_eq!(tr.accum.as_ref().map(|a| (a.micro_batches, a.pairs)), Some((1, 1)));
        assert_dpo_refusal(tr.apply(&mut m), "apply");
        assert_eq!(snapshot(&m, &tr)?, before);
        assert_eq!(tr.accum.as_ref().map(|a| (a.micro_batches, a.pairs)), Some((1, 1)));
        tr.discard();
        assert!(tr.accum.is_none());

        assert_dpo_refusal(tr.step_accum(&mut m, &[batch.clone(), batch.clone()]), "step_accum");
        assert_eq!(snapshot(&m, &tr)?, before);
        assert!(tr.accum.is_none());
    }
    Ok(())
}
