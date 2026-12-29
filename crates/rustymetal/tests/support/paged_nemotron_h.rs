//! Synthetic Nemotron-H checkpoints with two attention and two Mamba2 layers.

use reference::fp::{f32_to_bf16, f32_to_f16};
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::{Dtype, Result};
use std::path::Path;

pub fn write_paged_nemotron_fixture(path: &Path, moe: bool, dt: Dtype) -> Result<()> {
    let arch = if moe { "nemotron_h_moe" } else { "nemotron_h" };
    let key = |name: &str| format!("{arch}.{name}");
    let mut tokens: Vec<String> = (0..128).map(|i| format!("<t{i}>")).collect();
    for i in 33u8..127 {
        tokens[i as usize] = char::from(i).to_string();
    }
    tokens[10] = "Ċ".into();
    tokens[32] = "Ġ".into();
    let mut metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(Vec::new()))),
        (key("block_count"), Value::U32(5)),
        (key("context_length"), Value::U32(128)),
        (key("embedding_length"), Value::U32(32)),
        (key("vocab_size"), Value::U32(128)),
        (key("feed_forward_length"), Value::Array(ArrayValue::U32(vec![0, 32, 0, 0, 0]))),
        (key("attention.head_count"), Value::U32(4)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![0, 0, 2, 0, 2]))),
        (key("attention.key_length"), Value::U32(8)),
        (key("attention.value_length"), Value::U32(8)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("ssm.conv_kernel"), Value::U32(4)),
        (key("ssm.state_size"), Value::U32(16)),
        (key("ssm.group_count"), Value::U32(2)),
        (key("ssm.inner_size"), Value::U32(32)),
        (key("ssm.time_step_rank"), Value::U32(4)),
    ];
    if moe {
        metadata.extend([
            (key("expert_count"), Value::U32(4)),
            (key("expert_used_count"), Value::U32(2)),
            (key("expert_weights_norm"), Value::Bool(true)),
            (key("expert_weights_scale"), Value::F32(2.5)),
        ]);
    }
    let ggml_type = match dt {
        Dtype::F32 => GgmlType::F32,
        Dtype::F16 => GgmlType::F16,
        Dtype::BF16 => GgmlType::BF16,
        _ => panic!("unsupported fixture dtype {dt:?}"),
    };
    let mut specs = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut rng = Rng::new(401);
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let generate = || rng.uniform(-scale, scale) + center;
        let mut values: Vec<f32> = std::iter::repeat_with(generate).take(shape.iter().product()).collect();
        if name == "token_embd.weight" {
            // Preserve finite signed zeros and format-appropriate subnormals in token 1.
            let subnormal = match dt {
                Dtype::F16 => 2.0f32.powi(-24),
                Dtype::BF16 => f32::from_bits(1 << 16),
                _ => f32::from_bits(1),
            };
            values[32..36].copy_from_slice(&[0.0, -0.0, subnormal, -subnormal]);
            // Token 126 drives the nonfinite slot without affecting the neighboring slot.
            values[126 * 32] = f32::INFINITY;
        }
        let values = values.into_iter();
        let bytes = match dt {
            Dtype::BF16 => values.flat_map(|x| f32_to_bf16(x).to_le_bytes()).collect(),
            Dtype::F16 => values.flat_map(|x| f32_to_f16(x).to_le_bytes()).collect(),
            _ => values.flat_map(|x| x.to_le_bytes()).collect(),
        };
        specs.push(TensorSpec { name, ty: ggml_type, dims: shape.iter().rev().copied().collect() });
        blobs.push(bytes);
    };
    add("token_embd.weight".into(), &[128, 32], 0.5, 0.0);
    add("output_norm.weight".into(), &[32], 0.2, 1.0);
    add("output.weight".into(), &[128, 32], 0.3, 0.0);
    for layer in 0..5 {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        add(name("attn_norm.weight"), &[32], 0.2, 1.0);
        match layer {
            0 | 3 => {
                add(name("ssm_in.weight"), &[132, 32], 0.3, 0.0);
                add(name("ssm_conv1d.weight"), &[96, 4], 0.4, 0.0);
                add(name("ssm_conv1d.bias"), &[96], 0.1, 0.0);
                add(name("ssm_dt.bias"), &[4], 0.3, -0.5);
                add(name("ssm_a"), &[4, 1], 0.3, -1.0);
                add(name("ssm_d"), &[4, 1], 0.2, 1.0);
                add(name("ssm_norm.weight"), &[2, 16], 0.2, 1.0);
                add(name("ssm_out.weight"), &[32, 32], 0.3, 0.0);
            }
            1 if moe => {
                add(name("ffn_gate_inp.weight"), &[4, 32], 0.5, 0.0);
                add(name("exp_probs_b.bias"), &[4], 0.2, 0.0);
                add(name("ffn_up_exps.weight"), &[4, 32, 32], 0.4, 0.1);
                add(name("ffn_down_exps.weight"), &[4, 32, 32], 0.35, 0.0);
                add(name("ffn_up_shexp.weight"), &[32, 32], 0.4, 0.1);
                add(name("ffn_down_shexp.weight"), &[32, 32], 0.35, 0.0);
            }
            1 => {
                add(name("ffn_up.weight"), &[32, 32], 0.4, 0.1);
                add(name("ffn_down.weight"), &[32, 32], 0.35, 0.0);
            }
            _ => {
                add(name("attn_q.weight"), &[32, 32], 0.3, 0.0);
                add(name("attn_k.weight"), &[16, 32], 0.3, 0.0);
                add(name("attn_v.weight"), &[16, 32], 0.3, 0.0);
                add(name("attn_output.weight"), &[32, 32], 0.3, 0.0);
            }
        }
    }
    let mut writer = GgufWriter::new(std::fs::File::create(path).map_err(|err| rustymetal::Error::Io(err.to_string()))?, &metadata, specs)?;
    for blob in &blobs {
        writer.write_tensor(blob)?;
    }
    writer.finish()?;
    Ok(())
}

/// Synthetic 6-block Nemotron-H MoE checkpoint where Attention blocks (1, 4) precede MoE blocks (2, 5),
/// exercising mid-loop eager `MoeOffloadStore::eval_layer` after earlier paged KV writes.
#[allow(dead_code)]
pub fn write_paged_nemotron_attn_before_moe_fixture(path: &Path, dt: Dtype) -> Result<()> {
    let arch = "nemotron_h_moe";
    let key = |name: &str| format!("{arch}.{name}");
    let mut tokens: Vec<String> = (0..128).map(|i| format!("<t{i}>")).collect();
    for i in 33u8..127 {
        tokens[i as usize] = char::from(i).to_string();
    }
    tokens[10] = "Ċ".into();
    tokens[32] = "Ġ".into();
    let metadata = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(Vec::new()))),
        (key("block_count"), Value::U32(6)),
        (key("context_length"), Value::U32(128)),
        (key("embedding_length"), Value::U32(32)),
        (key("vocab_size"), Value::U32(128)),
        (key("feed_forward_length"), Value::Array(ArrayValue::U32(vec![0, 0, 32, 0, 0, 32]))),
        (key("attention.head_count"), Value::U32(4)),
        (key("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![0, 2, 0, 0, 2, 0]))),
        (key("attention.key_length"), Value::U32(8)),
        (key("attention.value_length"), Value::U32(8)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (key("ssm.conv_kernel"), Value::U32(4)),
        (key("ssm.state_size"), Value::U32(16)),
        (key("ssm.group_count"), Value::U32(2)),
        (key("ssm.inner_size"), Value::U32(32)),
        (key("ssm.time_step_rank"), Value::U32(4)),
        (key("expert_count"), Value::U32(4)),
        (key("expert_used_count"), Value::U32(2)),
        (key("expert_weights_norm"), Value::Bool(true)),
        (key("expert_weights_scale"), Value::F32(2.5)),
    ];
    let ggml_type = match dt {
        Dtype::F32 => GgmlType::F32,
        Dtype::F16 => GgmlType::F16,
        Dtype::BF16 => GgmlType::BF16,
        _ => panic!("unsupported fixture dtype {dt:?}"),
    };
    let mut specs = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut rng = Rng::new(709);
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let generate = || rng.uniform(-scale, scale) + center;
        let values = std::iter::repeat_with(generate).take(shape.iter().product());
        let bytes = match dt {
            Dtype::BF16 => values.flat_map(|x| f32_to_bf16(x).to_le_bytes()).collect(),
            Dtype::F16 => values.flat_map(|x| f32_to_f16(x).to_le_bytes()).collect(),
            _ => values.flat_map(|x| x.to_le_bytes()).collect(),
        };
        specs.push(TensorSpec { name, ty: ggml_type, dims: shape.iter().rev().copied().collect() });
        blobs.push(bytes);
    };
    add("token_embd.weight".into(), &[128, 32], 0.5, 0.0);
    add("output_norm.weight".into(), &[32], 0.2, 1.0);
    add("output.weight".into(), &[128, 32], 0.3, 0.0);
    for layer in 0..6 {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        add(name("attn_norm.weight"), &[32], 0.2, 1.0);
        match layer {
            0 | 3 => {
                add(name("ssm_in.weight"), &[132, 32], 0.3, 0.0);
                add(name("ssm_conv1d.weight"), &[96, 4], 0.4, 0.0);
                add(name("ssm_conv1d.bias"), &[96], 0.1, 0.0);
                add(name("ssm_dt.bias"), &[4], 0.3, -0.5);
                add(name("ssm_a"), &[4, 1], 0.3, -1.0);
                add(name("ssm_d"), &[4, 1], 0.2, 1.0);
                add(name("ssm_norm.weight"), &[2, 16], 0.2, 1.0);
                add(name("ssm_out.weight"), &[32, 32], 0.3, 0.0);
            }
            1 | 4 => {
                add(name("attn_q.weight"), &[32, 32], 0.3, 0.0);
                add(name("attn_k.weight"), &[16, 32], 0.3, 0.0);
                add(name("attn_v.weight"), &[16, 32], 0.3, 0.0);
                add(name("attn_output.weight"), &[32, 32], 0.3, 0.0);
            }
            _ => {
                add(name("ffn_gate_inp.weight"), &[4, 32], 0.5, 0.0);
                add(name("exp_probs_b.bias"), &[4], 0.2, 0.0);
                add(name("ffn_up_exps.weight"), &[4, 32, 32], 0.4, 0.1);
                add(name("ffn_down_exps.weight"), &[4, 32, 32], 0.35, 0.0);
                add(name("ffn_up_shexp.weight"), &[32, 32], 0.4, 0.1);
                add(name("ffn_down_shexp.weight"), &[32, 32], 0.35, 0.0);
            }
        }
    }
    let mut writer = GgufWriter::new(std::fs::File::create(path).map_err(|err| rustymetal::Error::Io(err.to_string()))?, &metadata, specs)?;
    for blob in &blobs {
        writer.write_tensor(blob)?;
    }
    writer.finish()?;
    Ok(())
}
