use reference::gguf_quant::quantize_q8_0;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::{Error, Result};
use std::path::Path;

pub const EOS: u32 = 30;
pub const PAD: u32 = 31;

pub fn write(path: &Path) -> Result<()> {
    let mut tokens: Vec<_> = ('a'..='z').map(|c| c.to_string()).collect();
    tokens.extend(["0", "1", "2", "3", "<eos>", "<pad>"].map(str::to_owned));
    let mut metadata = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        (
            "llama.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-5),
        ),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(tokens)),
        ),
        (
            "tokenizer.ggml.merges".into(),
            Value::Array(ArrayValue::String(Vec::new())),
        ),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(EOS)),
        ("tokenizer.ggml.padding_token_id".into(), Value::U32(PAD)),
    ];
    for (key, value) in [
        ("block_count", 1),
        ("context_length", 256),
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("rope.dimension_count", 16),
    ] {
        metadata.push((format!("llama.{key}"), Value::U32(value)));
    }

    let mut tensors = vec![
        ("token_embd.weight", vec![32, 32], GgmlType::F32),
        ("output.weight", vec![32, 32], GgmlType::Q8_0),
        ("output_norm.weight", vec![32], GgmlType::F32),
    ];
    for (name, input, output) in [
        ("blk.0.attn_q.weight", 32, 32),
        ("blk.0.attn_k.weight", 32, 16),
        ("blk.0.attn_v.weight", 32, 16),
        ("blk.0.attn_output.weight", 32, 32),
        ("blk.0.ffn_gate.weight", 32, 64),
        ("blk.0.ffn_up.weight", 32, 64),
        ("blk.0.ffn_down.weight", 64, 32),
    ] {
        tensors.push((name, vec![input, output], GgmlType::Q8_0));
    }
    tensors.extend([
        ("blk.0.attn_norm.weight", vec![32], GgmlType::F32),
        ("blk.0.ffn_norm.weight", vec![32], GgmlType::F32),
    ]);
    let specs = tensors
        .iter()
        .map(|(name, dims, ty)| TensorSpec {
            name: name.to_string(),
            ty: *ty,
            dims: dims.clone(),
        })
        .collect();
    let mut writer = GgufWriter::new(Vec::new(), &metadata, specs)?;
    let mut rng = Rng::new(0xcafe);
    for (name, dims, ty) in tensors {
        let values: Vec<f32> = (0..dims.iter().product())
            .map(|_| {
                if name.ends_with("norm.weight") {
                    1.0
                } else {
                    rng.uniform(-0.2, 0.2)
                }
            })
            .collect();
        let bytes = if ty == GgmlType::Q8_0 {
            let mut bytes = Vec::new();
            for row in values.chunks_exact(dims[0]) {
                bytes.extend(quantize_q8_0(row, None).map_err(Error::Format)?);
            }
            bytes
        } else {
            values.into_iter().flat_map(f32::to_le_bytes).collect()
        };
        writer.write_tensor(&bytes)?;
    }
    std::fs::write(path, writer.finish()?).map_err(|err| Error::Io(err.to_string()))
}
