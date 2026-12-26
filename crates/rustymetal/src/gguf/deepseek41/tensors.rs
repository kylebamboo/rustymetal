use std::cell::RefCell;
use std::collections::HashSet;

use super::super::{GgmlType, TensorInfo, tensor_load::TensorLoader};
use crate::moe::Experts;
use crate::nn::{Linear, RmsNorm};
use crate::{Array, Error, GgufFormat, Result};

pub(super) struct Tensors<'a> {
    pub loader: TensorLoader<'a>,
    pub used: RefCell<HashSet<String>>,
}

impl Tensors<'_> {
    pub fn need(&self, name: &str, dims: &[usize]) -> Result<&TensorInfo> {
        let info = self
            .loader
            .gguf
            .info(name)
            .ok_or_else(|| Error::Format(format!("deepseek41: missing required GGUF tensor {name:?}")))?;
        if info.dims != dims {
            return Err(Error::Format(format!(
                "deepseek41: tensor {name:?} has ggml dims {:?}, expected {dims:?}",
                info.dims
            )));
        }
        self.used.borrow_mut().insert(name.to_owned());
        Ok(info)
    }

    pub fn linear(&self, name: &str, input: usize, output: usize) -> Result<Linear> {
        self.need(name, &[input, output])?;
        self.loader.linear(name)
    }

    pub fn norm(&self, name: &str, width: usize) -> Result<RmsNorm> {
        self.need(name, &[width])?;
        self.loader.norm(name)
    }

    pub fn f32(&self, name: &str, dims: &[usize]) -> Result<Array> {
        let info = self.need(name, dims)?;
        let a = if info.ty.dtype().is_some() {
            self.loader.f32(name)?
        } else {
            let format = GgufFormat::from_ggml_type(info.ty.id())
                .ok_or_else(|| Error::Unsupported(format!("deepseek41: unsupported tensor type for {name:?}")))?;
            self.loader
                .gguf
                .gguf_weight(name, format, &info.shape())?
                .try_dequantize(crate::Dtype::F32)?
        };
        if a.to_vec()?.iter().any(|v| !v.is_finite()) {
            return Err(Error::Format(format!("deepseek41: non-finite weight {name:?}")));
        }
        Ok(a)
    }

    pub fn bias(&self, name: &str, i: usize, experts: usize) -> Result<Array> {
        let info = self.need(name, &[experts])?;
        if info.ty != GgmlType::F32 {
            return Err(Error::Format(format!("deepseek41: invalid exp_probs_b on layer {i}")));
        }
        self.f32(name, &[experts]).map_err(|e| match e {
            Error::Format(_) => Error::Format(format!("deepseek41: invalid exp_probs_b on layer {i}")),
            other => other,
        })
    }

    pub fn experts(&self, name: &str, input: usize, output: usize, count: usize) -> Result<Experts> {
        self.need(name, &[input, output, count])?;
        self.loader.experts(name)
    }

    pub fn groups(
        &self,
        name: &str,
        input: usize,
        output: usize,
        groups: usize,
    ) -> Result<Vec<Linear>> {
        let rows = output.checked_mul(groups).ok_or_else(|| {
            Error::Format(format!(
                "deepseek41: tensor {name:?} group row count overflows"
            ))
        })?;
        let info = self.loader.gguf.info(name).ok_or_else(|| {
            Error::Format(format!("deepseek41: missing required GGUF tensor {name:?}"))
        })?;
        if info.dims != [input, output, groups] && info.dims != [input, rows] {
            return Err(Error::Format(format!(
                "deepseek41: tensor {name:?} has ggml dims {:?}, expected {:?} or {:?}",
                info.dims,
                [input, output, groups],
                [input, rows]
            )));
        }
        self.used.borrow_mut().insert(name.to_owned());
        if info.ty.dtype().is_some() {
            let w = self
                .loader
                .dense(name)?
                .try_reshape(&[groups, output, input])?;
            return (0..groups)
                .map(|g| {
                    Ok(Linear::Dense {
                        w: w.try_slice(0, g, g + 1)?.try_reshape(&[output, input])?,
                        bias: None,
                    })
                })
                .collect();
        }
        let format = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
            Error::Unsupported(format!("deepseek41: unsupported tensor type for {name:?}"))
        })?;
        if format == GgufFormat::NVFP4 {
            let gguf = self.loader.gguf;
            let (t, image) = gguf.lookup(name)?;
            let raw = image.slice(t.offset, t.offset + t.nbytes)?;
            let scales = gguf.tensor_scale(name, rows, groups)?;
            let stride = t.nbytes / groups;
            let group_scales = (scales.len() / groups).max(1);
            let weights = (0..groups)
                .map(|g| {
                    let w = crate::GgufWeight::from_blocks_scaled(
                        &raw[g * stride..(g + 1) * stride],
                        format,
                        &[output, input],
                        gguf.device(),
                        if scales.len() == 1 {
                            &scales
                        } else {
                            &scales[g * group_scales..(g + 1) * group_scales]
                        },
                    )?;
                    Ok(Linear::Gguf { w, bias: None })
                })
                .collect::<Result<_>>()?;
            image.release(t.offset, t.offset + t.nbytes);
            return Ok(weights);
        }
        let w = self.loader.gguf.gguf_weight(name, format, &[rows, input])?;
        (0..groups)
            .map(|g| {
                Ok(Linear::Gguf {
                    w: w.try_slice_rows(g * output, (g + 1) * output)?,
                    bias: None,
                })
            })
            .collect()
    }
}
