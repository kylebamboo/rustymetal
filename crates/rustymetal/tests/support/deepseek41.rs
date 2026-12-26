use std::fs::File;

use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::tmp_path::TmpPath;
use crate::{Error, Result};

pub(crate) fn fixture(
    tag: &str,
    omit: Option<&str>,
    alter: impl FnOnce(&mut Vec<(String, Value)>),
) -> Result<TmpPath> {
    fixture_dtype(tag, GgmlType::F32, omit, alter)
}

pub(crate) fn fixture_dtype(
    tag: &str,
    dtype: GgmlType,
    omit: Option<&str>,
    alter: impl FnOnce(&mut Vec<(String, Value)>),
) -> Result<TmpPath> {
    let (mut meta, tensors) = fixture_parts(dtype, 4, 4, 2, omit);
    alter(&mut meta);
    write_fixture(tag, &meta, tensors, |_| None)
}

pub(crate) fn fixture_parts(
    dtype: GgmlType,
    width: usize,
    expert: usize,
    engram: usize,
    omit: Option<&str>,
) -> (Vec<(String, Value)>, Vec<TensorSpec>) {
    let mut meta = vec![(
        "general.architecture".to_string(),
        Value::String("deepseek41".into()),
    )];
    for (key, n) in [
        ("block_count", 40),
        ("embedding_length", width as u32),
        ("context_length", 2048),
        ("vocab_size", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", width as u32),
        ("attention.q_lora_rank", 3),
        ("attention.output_lora_rank", 2),
        ("attention.output_group_count", 2),
        ("attention.sliding_window", 4),
        ("attention.indexer.head_count", 2),
        ("attention.indexer.key_length", 2),
        ("attention.indexer.top_k", 2),
        ("attention.indexer.candidate_source_layer", 2),
        ("attention.indexer.candidate_block_size", 2),
        ("attention.indexer.candidate_top_k_blocks", 1),
        ("expert_count", 2),
        ("expert_used_count", 2),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", expert as u32),
        ("expert_gating_func", 4),
        ("rope.dimension_count", 2),
        ("hyper_connection.count", 2),
        ("hyper_connection.sinkhorn_iterations", 3),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 1),
        ("embedding_length_per_layer_input", engram as u32),
        ("engram.pad_token_id", 0),
        ("ple.image_token_id", 7),
        ("rope.scaling.original_context_length", 8),
    ] {
        meta.push((format!("deepseek41.{key}"), Value::U32(n)));
    }
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", Value::F32(1e-5)),
        ("attention.compress_rope_freq_base", Value::F32(40000.0)),
        ("rope.scaling.type", Value::String("yarn".into())),
        ("rope.scaling.factor", Value::F32(2.0)),
        ("expert_weights_norm", Value::Bool(true)),
        ("expert_weights_scale", Value::F32(1.0)),
        ("hyper_connection.epsilon", Value::F32(1e-6)),
        ("swiglu_clamp_exp", Value::F32(0.25)),
        (
            "engram.token_map",
            Value::Array(ArrayValue::I32(vec![3, 1, -1, 2, 4, 6, 7, 0])),
        ),
        ("ple.layers", Value::Array(ArrayValue::U32(vec![1, 14]))),
        (
            "ple.layer_multipliers",
            Value::Array(ArrayValue::U64(vec![3, 5, 7, 9, 11, 13])),
        ),
        (
            "ple.head_offsets",
            Value::Array(ArrayValue::U64(vec![0, 3, 6, 9])),
        ),
        (
            "ple.head_vocab_sizes",
            Value::Array(ArrayValue::U64(vec![3; 4])),
        ),
        (
            "attention.kv_source_layers",
            Value::Array(ArrayValue::U32(vec![1, 2])),
        ),
        (
            "attention.indexer.source_layers",
            Value::Array(ArrayValue::U32(vec![1, 2, 3])),
        ),
        (
            "attention.compress_ratios",
            Value::Array(ArrayValue::U32([vec![0, 1], vec![2; 38]].concat())),
        ),
    ] {
        meta.push((format!("deepseek41.{key}"), value));
    }
    let mut tensors = Vec::new();
    let mut push = |name: &str, dims: &[usize]| {
        if omit != Some(name) {
            tensors.push(TensorSpec {
                name: name.into(),
                ty: if name.ends_with(".bias") {
                    GgmlType::F32
                } else {
                    dtype
                },
                dims: dims.to_vec(),
            });
        }
    };
    push("token_embd.weight", &[width, 8]);
    push("output_norm.weight", &[width]);
    push("output.weight", &[width, 8]);
    push("per_layer_token_embd.weight", &[engram, 12]);
    for layer in 0..40 {
        let mut w = |name: &str, dims: &[usize]| push(&format!("blk.{layer}.{name}.weight"), dims);
        for (name, dims) in [
            ("attn_norm", &[width][..]),
            ("attn_sinks", &[2]),
            ("attn_q_a", &[width, 3]),
            ("attn_q_a_norm", &[3]),
            ("attn_q_b", &[3, 2 * width]),
            ("attn_kv", &[width, width]),
            ("attn_kv_norm", &[width]),
            ("attn_output_a", &[width, 2, 2]),
            ("attn_output_b", &[4, width]),
            ("ffn_norm", &[width]),
            ("ffn_gate_inp", &[width, 2]),
            ("ffn_gate_exps", &[width, expert, 2]),
            ("ffn_up_exps", &[width, expert, 2]),
            ("ffn_down_exps", &[expert, width, 2]),
            ("ffn_gate_shexp", &[width, expert]),
            ("ffn_up_shexp", &[width, expert]),
            ("ffn_down_shexp", &[expert, width]),
        ] {
            w(name, dims);
        }
        for part in ["attn", "ffn"] {
            w(&format!("hc_{part}_fn"), &[2 * width, 8]);
            w(&format!("hc_{part}_base"), &[8]);
            w(&format!("hc_{part}_scale"), &[3]);
        }
        if matches!(layer, 1 | 2) {
            w("attn_compressor_kv", &[width, width]);
            w("attn_compressor_norm", &[width]);
            w("indexer.attn_k", &[width, 2]);
            w("indexer.k_norm", &[2]);
        }
        if layer == 2 {
            w("attn_compressor_gate", &[width, width]);
        }
        if matches!(layer, 1..=3) {
            w("indexer.attn_q_b", &[3, 4]);
            w("indexer.proj", &[width, 2]);
        }
        if matches!(layer, 1 | 14) {
            w("engram_kv", &[2 * engram, 3 * width]);
            w("engram_gate", &[width, 2]);
        }
        push(&format!("blk.{layer}.exp_probs_b.bias"), &[2]);
    }
    (meta, tensors)
}

pub(crate) fn write_fixture(
    tag: &str,
    meta: &[(String, Value)],
    tensors: Vec<TensorSpec>,
    mut raw: impl FnMut(&TensorSpec) -> Option<Vec<u8>>,
) -> Result<TmpPath> {
    let path = TmpPath::new(tag, "gguf");
    let mut writer = GgufWriter::new(
        File::create(&*path).map_err(|e| Error::Format(e.to_string()))?,
        meta,
        tensors.clone(),
    )?;
    for spec in &tensors {
        if let Some(data) = raw(spec) {
            writer.write_tensor(&data)?;
            continue;
        }
        let norm = spec.name.ends_with("_norm.weight");
        let seed: usize = spec.name.bytes().map(usize::from).sum();
        let count = spec.dims.iter().product::<usize>();
        let value = |i| {
            if norm {
                1.0
            } else {
                reference::ops::mul(
                    reference::ops::sub(((seed + i * 13) % 23) as f32, 11.0),
                    0.03125,
                )
            }
        };
        let mut data = Vec::with_capacity(spec.nbytes()?);
        if let Some(format) = reference::gguf::GgufFormat::from_ggml_type(spec.ty.id()) {
            let width = spec.dims[0];
            for row in (0..count).step_by(width) {
                let values = (row..row + width).map(value).collect::<Vec<_>>();
                data.extend(
                    reference::gguf_quant::quantize(format, &values, None)
                        .map_err(Error::Format)?,
                );
            }
        } else {
            for i in 0..count {
                let v = value(i);
                match spec.ty {
                    GgmlType::F16 => data.extend(reference::fp::f32_to_f16(v).to_le_bytes()),
                    GgmlType::BF16 => data.extend(reference::fp::f32_to_bf16(v).to_le_bytes()),
                    GgmlType::F8_E4M3 => data.push([0x20, 0xa8, 0x30][i % 3]),
                    _ => data.extend(v.to_le_bytes()),
                }
            }
        }
        writer.write_tensor(&data)?;
    }
    writer.finish()?;
    Ok(path)
}
