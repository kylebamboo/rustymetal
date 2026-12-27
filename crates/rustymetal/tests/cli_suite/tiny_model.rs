#![allow(clippy::unwrap_used)] // Synthetic test fixture.

use std::path::Path;

/// Tiny 1-layer Qwen3 BF16 safetensors checkpoint (vocab 64, hidden 32) + `tokenizer.json`.
pub(crate) fn write_tiny_model(model_dir: &Path) {
    write_tiny_model_with_head_dim(model_dir, 16);
}

pub(super) fn write_tiny_model_with_head_dim(model_dir: &Path, head_dim: usize) {
    use reference::rng::Rng;
    use rustymetal::{Array, Device, Dtype, safetensors};

    std::fs::create_dir_all(model_dir).unwrap();
    let (v, d) = (64usize, 2 * head_dim);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{head_dim},"intermediate_size":64,"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    std::fs::write(model_dir.join("config.json"), cfg_json).unwrap();

    // Minimal word-level/character tokenizer.json covering ASCII letters & spaces in vocab 0..64
    let mut vocab_entries = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string()];
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".chars().enumerate() {
        vocab_entries.push(format!("\"{ch}\":{}", idx + 2));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    std::fs::write(model_dir.join("tokenizer.json"), tok_json).unwrap();

    let mut r = Rng::new(77);
    let mut make = |shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)
    };
    let tensors_owned = vec![
        ("model.embed_tokens.weight", make(&[v, d], 0.3, 0.0)),
        ("model.layers.0.self_attn.q_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.k_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.v_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.o_proj.weight", make(&[d, d], 0.2, 0.0)),
        ("model.layers.0.self_attn.q_norm.weight", make(&[head_dim], 0.1, 1.0)),
        ("model.layers.0.self_attn.k_norm.weight", make(&[head_dim], 0.1, 1.0)),
        ("model.layers.0.input_layernorm.weight", make(&[d], 0.1, 1.0)),
        ("model.layers.0.post_attention_layernorm.weight", make(&[d], 0.1, 1.0)),
        ("model.layers.0.mlp.gate_proj.weight", make(&[64, d], 0.2, 0.0)),
        ("model.layers.0.mlp.up_proj.weight", make(&[64, d], 0.2, 0.0)),
        ("model.layers.0.mlp.down_proj.weight", make(&[d, 64], 0.2, 0.0)),
        ("model.norm.weight", make(&[d], 0.1, 1.0)),
        ("lm_head.weight", make(&[v, d], 0.2, 0.0)),
    ];
    let refs: Vec<(&str, &Array)> = tensors_owned.iter().map(|(k, a)| (*k, a)).collect();
    safetensors::save(model_dir.join("model.safetensors"), &refs, &[]).unwrap();
}
