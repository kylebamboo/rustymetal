//! Synthetic 2-layer Gemma 4 Hugging Face multi-shard BF16 safetensors checkpoint (layer 0
//! sliding-attention with `v_proj`, layer 1 global `attention_k_eq_v` without `v_proj`, each with
//! a parallel Dense + 4-expert GeGLU MoE branch, untied root `lm_head`): the fixture for the
//! zero-copy mapped-weight tests (`docs/FP_CONTRACT_GEMMA4.md` §2.4 / §5).
//!
//! All 46 tensors are small enough that every mapped bucket is one 16 KiB page; 38 are `BF16`
//! and 8 are `F32` (`layer_scalar`, `router.proj.weight`, `router.scale`,
//! `router.per_expert_scale` per layer).
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use rustymetal::{Array, Device, Dtype};
use std::path::Path;

pub(crate) const D: usize = 32;
pub(crate) const H: usize = 4;
pub(crate) const HKV: usize = 2;
pub(crate) const HKV_GLOBAL: usize = 1;
pub(crate) const HD_SWA: usize = 8;
pub(crate) const HD_GLOBAL: usize = 16;
pub(crate) const F: usize = 32;
pub(crate) const I_MOE: usize = 16;
pub(crate) const E: usize = 4;
pub(crate) const TOP_K: usize = 2;
pub(crate) const V: usize = 64;
pub(crate) const L: usize = 2;
pub(crate) const PREFIX: &str = "model.language_model.";
pub(crate) const TENSOR_COUNT: usize = 46;
pub(crate) const PAGE_BUCKET: usize = 16_384;
pub(crate) const TOKENS: [u32; 8] = [3, 17, 44, 0, 29, 8, 51, 12];

/// `config.json` of the synthetic checkpoint. The literal `"text_config":{"model_type":"gemma4_text",`
/// is the marker [`config_with_text_field`] inserts extra text-config keys after.
pub(crate) fn config_json() -> String {
    format!(
        r#"{{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "text_config": {{"model_type":"gemma4_text",
    "hidden_size": {D}, "num_hidden_layers": {L}, "num_attention_heads": {H},
    "num_key_value_heads": {HKV}, "head_dim": {HD_SWA}, "global_head_dim": {HD_GLOBAL},
    "num_global_key_value_heads": {HKV_GLOBAL}, "attention_k_eq_v": true,
    "intermediate_size": {F}, "moe_intermediate_size": {I_MOE}, "num_experts": {E},
    "top_k_experts": {TOP_K}, "enable_moe_block": true, "vocab_size": {V},
    "rms_norm_eps": 1e-06, "sliding_window": 4, "tie_word_embeddings": false,
    "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": 30.0,
    "layer_types": ["sliding_attention", "full_attention"],
    "rope_parameters": {{
      "sliding_attention": {{"rope_type": "default", "rope_theta": 10000.0}},
      "full_attention": {{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}}
    }}
  }}
}}"#
    )
}

/// [`config_json`] with `extra` keys inserted at the start of `text_config`
/// (`extra` is a comma-separated list of `"k":v` entries).
pub(crate) fn config_with_text_field(extra: &str) -> String {
    let marker = r#""text_config": {"model_type":"gemma4_text","#;
    assert!(config_json().contains(marker), "config marker changed");
    config_json().replace(marker, &format!(r#""text_config": {{"model_type":"gemma4_text",{extra},"#))
}

/// [`config_json`] with the first literal `from` replaced by `to`.
pub(crate) fn config_replace(from: &str, to: &str) -> String {
    let c = config_json();
    assert!(c.contains(from), "config literal {from:?} not found");
    c.replacen(from, to, 1)
}

fn vals(n: usize, seed: u64, scale: f32, center: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            center + u * scale
        })
        .collect()
}

fn tensor(shape: &[usize], seed: u64, scale: f32, center: f32, dt: Dtype) -> Array {
    let n: usize = shape.iter().product();
    let a = Array::from_slice(&vals(n, seed, scale, center), shape, Device::Cpu).unwrap();
    if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }
}

/// Every tensor of the synthetic checkpoint, in file order.
pub(crate) fn tensors() -> Vec<(String, Array)> {
    let mut out: Vec<(String, Array)> = Vec::new();
    let mut seed = 7000u64;
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32, dt: Dtype| {
        seed += 1;
        out.push((name, tensor(shape, seed, scale, center, dt)));
    };
    let (bf, f32_) = (Dtype::BF16, Dtype::F32);
    let w = |_o: usize, k: usize| 0.6 / (k as f32).sqrt();
    add(format!("{PREFIX}embed_tokens.weight"), &[V, D], 0.4, 0.0, bf);
    for i in 0..L {
        let l = format!("{PREFIX}layers.{i}");
        let (hd, hkv, has_v) = if i == 0 { (HD_SWA, HKV, true) } else { (HD_GLOBAL, HKV_GLOBAL, false) };
        add(format!("{l}.self_attn.q_proj.weight"), &[H * hd, D], w(H * hd, D), 0.0, bf);
        add(format!("{l}.self_attn.k_proj.weight"), &[hkv * hd, D], w(hkv * hd, D), 0.0, bf);
        if has_v {
            add(format!("{l}.self_attn.v_proj.weight"), &[hkv * hd, D], w(hkv * hd, D), 0.0, bf);
        }
        add(format!("{l}.self_attn.o_proj.weight"), &[D, H * hd], w(D, H * hd), 0.0, bf);
        add(format!("{l}.self_attn.q_norm.weight"), &[hd], 0.2, 1.0, bf);
        add(format!("{l}.self_attn.k_norm.weight"), &[hd], 0.2, 1.0, bf);
        add(format!("{l}.input_layernorm.weight"), &[D], 0.2, 1.0, bf);
        add(format!("{l}.post_attention_layernorm.weight"), &[D], 0.2, 1.0, bf);
        add(format!("{l}.pre_feedforward_layernorm.weight"), &[D], 0.2, 1.0, bf);
        add(format!("{l}.post_feedforward_layernorm.weight"), &[D], 0.2, 1.0, bf);
        add(format!("{l}.mlp.gate_proj.weight"), &[F, D], w(F, D), 0.0, bf);
        add(format!("{l}.mlp.up_proj.weight"), &[F, D], w(F, D), 0.0, bf);
        add(format!("{l}.mlp.down_proj.weight"), &[D, F], w(D, F), 0.0, bf);
        add(format!("{l}.layer_scalar"), &[1], 0.1, 1.0, f32_);
        add(format!("{l}.router.proj.weight"), &[E, D], 0.5, 0.0, f32_);
        add(format!("{l}.router.scale"), &[D], 0.1, 1.0, f32_);
        add(format!("{l}.router.per_expert_scale"), &[E], 0.1, 1.0, f32_);
        add(format!("{l}.experts.gate_up_proj"), &[E, 2 * I_MOE, D], w(2 * I_MOE, D), 0.0, bf);
        add(format!("{l}.experts.down_proj"), &[E, D, I_MOE], w(D, I_MOE), 0.0, bf);
        add(format!("{l}.pre_feedforward_layernorm_2.weight"), &[D], 0.2, 1.0, bf);
        add(format!("{l}.post_feedforward_layernorm_1.weight"), &[D], 0.2, 1.0, bf);
        add(format!("{l}.post_feedforward_layernorm_2.weight"), &[D], 0.2, 1.0, bf);
    }
    add(format!("{PREFIX}norm.weight"), &[D], 0.2, 1.0, bf);
    add("lm_head.weight".into(), &[V, D], w(V, D), 0.0, bf);
    out
}

fn save_shard(path: &Path, ts: &[(String, Array)]) {
    let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustymetal::safetensors::save(path, &refs, &[("format", "pt")]).unwrap();
}

/// Write `config.json`, two shards (`model-00001-of-00002.safetensors`: embed + layer 0;
/// `model-00002-of-00002.safetensors`: layer 1 + norm + lm_head) and the HF index.
pub(crate) fn write_checkpoint(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config_json()).unwrap();
    let all = tensors();
    let l0 = format!("{PREFIX}layers.0.");
    let embed = format!("{PREFIX}embed_tokens");
    let in_shard1 = |n: &str| n.starts_with(&embed) || n.starts_with(&l0);
    let s1: Vec<(String, Array)> = all.iter().filter(|(n, _)| in_shard1(n)).cloned().collect();
    let s2: Vec<(String, Array)> = all.iter().filter(|(n, _)| !in_shard1(n)).cloned().collect();
    let (f1, f2) = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors");
    save_shard(&dir.join(f1), &s1);
    save_shard(&dir.join(f2), &s2);
    let mut map: Vec<String> = Vec::new();
    for (n, _) in &s1 {
        map.push(format!("\"{n}\":\"{f1}\""));
    }
    for (n, _) in &s2 {
        map.push(format!("\"{n}\":\"{f2}\""));
    }
    let total: usize = all.iter().map(|(_, a)| a.size() * a.dtype().size()).sum();
    let idx = format!("{{\"metadata\":{{\"total_size\":{total}}},\"weight_map\":{{{}}}}}", map.join(","));
    std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();
}

/// Write `config.json` and a single `model.safetensors` (the refusal/config-override cases).
pub(crate) fn write_single(dir: &Path, config: &str, ts: &[(String, Array)]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), config).unwrap();
    save_shard(&dir.join("model.safetensors"), ts);
}

/// One allocator bucket (page-rounded) for `bytes`.
pub(crate) fn bucket(bytes: usize) -> usize {
    bytes.max(1).div_ceil(PAGE_BUCKET) * PAGE_BUCKET
}

/// Mapped bytes `weight_bytes_split().1` counts for the synthetic checkpoint: one bucket per
/// distinct tensor (the gate/up expert views unwrap to their one `gate_up_proj` source).
pub(crate) fn expected_mapped_bytes() -> usize {
    tensors().iter().map(|(_, a)| bucket(a.size() * a.dtype().size())).sum()
}

/// Raw data-section bytes of the synthetic checkpoint (sum over tensors, no page rounding).
pub(crate) fn raw_weight_bytes() -> usize {
    tensors().iter().map(|(_, a)| a.size() * a.dtype().size()).sum()
}
