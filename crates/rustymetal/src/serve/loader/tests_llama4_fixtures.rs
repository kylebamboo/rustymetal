//! Synthetic Llama 4 GGUF fixture builders for `serve::loader::tests_llama4`.

use crate::{Error, Result};

#[allow(clippy::too_many_arguments)]
pub(super) fn write_l4_dense_gguf(
    path: &std::path::Path,
    layers: usize,
    h: usize,
    hkv: usize,
    hd: usize,
    ff: usize,
    v: usize,
    swa: usize,
    ty: crate::gguf::GgmlType,
) -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};

    let d = h * hd;
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), Value::U32(layers as u32)),
        ("llama4.context_length".into(), Value::U32(4096)),
        ("llama4.embedding_length".into(), Value::U32(d as u32)),
        ("llama4.feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.attention.head_count".into(), Value::U32(h as u32)),
        ("llama4.attention.head_count_kv".into(), Value::U32(hkv as u32)),
        ("llama4.attention.key_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.value_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), Value::U32(swa as u32)),
        ("llama4.attention.temperature_floor_scale".into(), Value::U32(6)),
        ("llama4.attention.temperature_scale".into(), Value::F32(0.1)),
        ("llama4.rope.dimension_count".into(), Value::U32(hd as u32)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), Value::U32(4)),
        ("llama4.expert_used_count".into(), Value::U32(1)),
        ("llama4.expert_feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.vocab_size".into(), Value::U32(v as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect())),
        ),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; v]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut push = |name: String, dims: Vec<usize>, scale: f32, base: f32, t: GgmlType| {
        let n: usize = dims.iter().product();
        let bytes: Vec<u8> = match t {
            GgmlType::F32 => (0..n)
                .map(|i| base + ((i % 17) as f32 - 8.0) * scale)
                .flat_map(f32::to_le_bytes)
                .collect(),
            GgmlType::BF16 => (0..n)
                .flat_map(|i| {
                    let x = base + ((i % 17) as f32 - 8.0) * scale;
                    (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()
                })
                .collect(),
            other => panic!("unsupported test GgmlType {other:?}"),
        };
        blobs.push(bytes);
        specs.push(TensorSpec { name, ty: t, dims });
    };
    push("token_embd.weight".into(), vec![d, v], 0.004, 0.01, ty);
    push("output_norm.weight".into(), vec![d], 0.01, 1.0, GgmlType::F32);
    push("output.weight".into(), vec![d, v], 0.004, 0.01, ty);
    for i in 0..layers {
        push(format!("blk.{i}.attn_norm.weight"), vec![d], 0.01, 1.0, GgmlType::F32);
        push(format!("blk.{i}.attn_q.weight"), vec![d, h * hd], 0.003, 0.0, ty);
        push(format!("blk.{i}.attn_k.weight"), vec![d, hkv * hd], 0.003, 0.0, ty);
        push(format!("blk.{i}.attn_v.weight"), vec![d, hkv * hd], 0.003, 0.0, ty);
        push(format!("blk.{i}.attn_output.weight"), vec![h * hd, d], 0.003, 0.0, ty);
        push(format!("blk.{i}.ffn_norm.weight"), vec![d], 0.01, 1.0, GgmlType::F32);
        push(format!("blk.{i}.ffn_gate.weight"), vec![d, ff], 0.003, 0.0, ty);
        push(format!("blk.{i}.ffn_up.weight"), vec![d, ff], 0.003, 0.0, ty);
        push(format!("blk.{i}.ffn_down.weight"), vec![ff, d], 0.003, 0.0, ty);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

pub(super) fn write_l4_moe_gguf(path: &std::path::Path, expert_ty: crate::gguf::GgmlType) -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};

    let (layers, h, hkv, hd, d, ff, n_exp, v) = (4usize, 4, 2, 16, 64, 128, 16, 64);
    let md = vec![
        ("general.architecture".into(), Value::String("llama4".into())),
        ("llama4.block_count".into(), Value::U32(layers as u32)),
        ("llama4.context_length".into(), Value::U32(4096)),
        ("llama4.embedding_length".into(), Value::U32(d as u32)),
        ("llama4.feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.attention.head_count".into(), Value::U32(h as u32)),
        ("llama4.attention.head_count_kv".into(), Value::U32(hkv as u32)),
        ("llama4.attention.key_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.value_length".into(), Value::U32(hd as u32)),
        ("llama4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("llama4.attention.sliding_window".into(), Value::U32(64)),
        ("llama4.rope.dimension_count".into(), Value::U32(hd as u32)),
        ("llama4.rope.freq_base".into(), Value::F32(500_000.0)),
        ("llama4.expert_count".into(), Value::U32(n_exp as u32)),
        ("llama4.expert_used_count".into(), Value::U32(1)),
        ("llama4.expert_feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama4.interleave_moe_layer_step".into(), Value::U32(1)),
        ("llama4.vocab_size".into(), Value::U32(v as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("llama4".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect())),
        ),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(vec![1; v]))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut push = |name: String, dims: Vec<usize>, ty: GgmlType| {
        let n: usize = dims.iter().product();
        blobs.push(vec![0u8; n * ty.type_size()]);
        specs.push(TensorSpec { name, ty, dims });
    };
    push("token_embd.weight".into(), vec![d, v], GgmlType::F32);
    push("output_norm.weight".into(), vec![d], GgmlType::F32);
    push("output.weight".into(), vec![d, v], GgmlType::F32);
    for i in 0..layers {
        push(format!("blk.{i}.attn_norm.weight"), vec![d], GgmlType::F32);
        push(format!("blk.{i}.attn_q.weight"), vec![d, h * hd], GgmlType::F32);
        push(format!("blk.{i}.attn_k.weight"), vec![d, hkv * hd], GgmlType::F32);
        push(format!("blk.{i}.attn_v.weight"), vec![d, hkv * hd], GgmlType::F32);
        push(format!("blk.{i}.attn_output.weight"), vec![h * hd, d], GgmlType::F32);
        push(format!("blk.{i}.ffn_norm.weight"), vec![d], GgmlType::F32);
        push(format!("blk.{i}.ffn_gate_inp.weight"), vec![d, n_exp], GgmlType::F32);
        push(format!("blk.{i}.ffn_gate_exps.weight"), vec![d, ff, n_exp], expert_ty);
        push(format!("blk.{i}.ffn_up_exps.weight"), vec![d, ff, n_exp], expert_ty);
        push(format!("blk.{i}.ffn_down_exps.weight"), vec![ff, d, n_exp], expert_ty);
        push(format!("blk.{i}.ffn_gate_shexp.weight"), vec![d, ff], GgmlType::F32);
        push(format!("blk.{i}.ffn_up_shexp.weight"), vec![d, ff], GgmlType::F32);
        push(format!("blk.{i}.ffn_down_shexp.weight"), vec![ff, d], GgmlType::F32);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}
