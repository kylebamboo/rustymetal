//! Tensor loading helpers for mmproj files: dense F32 / F16 / BF16 tensors become arrays (views
//! of the mapped file), block-quantised matrices become GGUF linears.

use crate::gguf::Gguf;
use crate::nn::Linear;
use crate::{Array, Dtype, Error, GgufFormat, Result};

pub(crate) fn tensor(g: &Gguf, name: &str) -> Result<Array> {
    g.array(name).map_err(|e| match e {
        Error::InvalidArgument(_) => Error::Format(format!("mmproj: missing tensor {name}")),
        other => other,
    })
}

/// An F32 copy of a 1-D or N-D float tensor (norm weights, biases, tables).
pub(crate) fn tensor_f32(g: &Gguf, name: &str) -> Result<Array> {
    let a = tensor(g, name)?;
    if a.dtype() == Dtype::F32 { Ok(a) } else { a.try_astype(Dtype::F32) }
}

/// A `[out, in]` matrix `{name}.weight` (+ optional `{name}.bias`, F32) as a [`Linear`].
pub(crate) fn linear(g: &Gguf, name: &str, with_bias: bool) -> Result<Linear> {
    let wname = format!("{name}.weight");
    let info = g.info(&wname).ok_or_else(|| Error::Format(format!("mmproj: missing tensor {wname}")))?;
    let shape = info.shape();
    if shape.len() != 2 {
        return Err(Error::Format(format!("mmproj: {wname} has shape {shape:?}, expected a matrix")));
    }
    let bias = if with_bias {
        let b = tensor_f32(g, &format!("{name}.bias"))?;
        if b.shape() != [shape[0]] {
            return Err(Error::Format(format!(
                "mmproj: {name}.bias has shape {:?}, expected [{}]",
                b.shape(),
                shape[0]
            )));
        }
        Some(b)
    } else {
        None
    };
    if info.ty.dtype().is_some() {
        return Ok(Linear::Dense { w: tensor(g, &wname)?, bias });
    }
    let fmt = GgufFormat::from_ggml_type(info.ty.id())
        .ok_or_else(|| Error::Unsupported(format!("mmproj tensor {wname} has unsupported type {}", info.ty.name())))?;
    Ok(Linear::Gguf { w: g.gguf_weight(&wname, fmt, &shape)?, bias })
}

/// Like [`linear`], loading `{name}.bias` if present in `g` and leaving `bias = None` otherwise
/// (e.g., `a.blk.{i}.attn_k` in Whisper / `qwen2.5o` where key projection has no bias).
pub(crate) fn linear_opt_bias(g: &Gguf, name: &str) -> Result<Linear> {
    linear(g, name, has(g, &format!("{name}.bias")))
}

/// Whether a tensor exists.
pub(crate) fn has(g: &Gguf, name: &str) -> bool {
    g.info(name).is_some()
}
