//! Write a trained draft checkpoint in the selected tensor format.

use crate::gguf::{GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::json::Json;
use crate::nn::draft_checkpoint::{DraftCheckpoint, DraftField};
use crate::{Dtype, Error, Result};
use std::io::BufWriter;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputQuant {
    Bf16,
    Q8,
    Q4K,
}

fn io(e: std::io::Error) -> Error {
    Error::Io(e.to_string())
}

/// Write the checkpoint to a new directory with its optional RMVF frequency table.
pub fn save_draft_head(out: &Path, checkpoint: &DraftCheckpoint, quant: OutputQuant) -> Result<()> {
    std::fs::create_dir(out).map_err(io)?;
    if !checkpoint.frequency_table.is_empty() {
        std::fs::write(out.join("mtp_vocab_freq.bin"), &checkpoint.frequency_table).map_err(io)?;
    }
    if quant == OutputQuant::Bf16 {
        let bf16 = checkpoint
            .weights
            .iter()
            .map(|(_, x)| x.try_astype(Dtype::BF16))
            .collect::<Result<Vec<_>>>()?;
        let tensors: Vec<_> = checkpoint
            .weights
            .iter()
            .map(|(name, _)| *name)
            .zip(&bf16)
            .collect();
        crate::safetensors::save(out.join("model.safetensors"), &tensors, &[])?;
        let doc = Json::Object(
            checkpoint
                .fields
                .iter()
                .map(|(key, field)| {
                    let value = match field {
                        DraftField::Size(n) => Json::from_u64(*n as u64),
                        DraftField::Text(s) => Json::String(s.clone()),
                    };
                    (key.to_string(), value)
                })
                .collect(),
        );
        return std::fs::write(out.join("config.json"), doc.to_json()).map_err(io);
    }
    let fmt = if quant == OutputQuant::Q8 {
        reference::gguf::GgufFormat::Q8_0
    } else {
        reference::gguf::GgufFormat::Q4K
    };
    let ty = if quant == OutputQuant::Q8 {
        GgmlType::Q8_0
    } else {
        GgmlType::Q4_K
    };
    let specs: Vec<_> = checkpoint
        .weights
        .iter()
        .map(|&(name, ref w)| {
            let dims: Vec<_> = w.shape().iter().copied().rev().collect();
            let ty = if dims.len() == 2 && dims[0].is_multiple_of(ty.block_size()) {
                ty
            } else {
                GgmlType::BF16
            };
            TensorSpec {
                name: name.into(),
                ty,
                dims,
            }
        })
        .collect();
    let metadata: Vec<_> = checkpoint
        .fields
        .iter()
        .map(|(key, field)| {
            let value = match field {
                DraftField::Size(n) => Value::U64(*n as u64),
                DraftField::Text(s) => Value::String(s.clone()),
            };
            (key.to_string(), value)
        })
        .collect();
    let file = std::fs::File::create(out.join("model.gguf")).map_err(io)?;
    let mut writer = GgufWriter::new(BufWriter::new(file), &metadata, specs.clone())?;
    for (spec, (_, w)) in specs.iter().zip(&checkpoint.weights) {
        writer.begin_tensor()?;
        let width = spec.dims[0];
        for row in w.to_vec()?.chunks_exact(width) {
            let bytes: Vec<u8> = if spec.ty == GgmlType::BF16 {
                row.iter()
                    .flat_map(|&x| reference::fp::f32_to_bf16(x).to_le_bytes())
                    .collect()
            } else {
                reference::gguf_quant::quantize(fmt, row, None).map_err(Error::InvalidArgument)?
            };
            writer.write_tensor_chunk(&bytes)?;
        }
        writer.end_tensor()?;
    }
    let file = writer
        .finish()?
        .into_inner()
        .map_err(|e| io(e.into_error()))?;
    file.sync_all().map_err(io)
}
