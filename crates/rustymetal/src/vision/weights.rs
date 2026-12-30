//! The projector loaders use the same tensor checks for headers and materialized weights.

use crate::gguf::{Gguf, Header, TensorInfo};
use crate::nn::Linear;
use crate::{Array, Dtype, Error, GgufFormat, Result};
use std::cell::Cell;
use std::collections::HashMap;

pub(crate) trait TensorShape: Sized {
    fn shape(&self) -> &[usize];
    fn reshape(self, shape: &[usize]) -> Result<Self>;
    fn host_values(&self) -> Result<Vec<f32>>;

    fn ndim(&self) -> usize {
        self.shape().len()
    }
}

impl TensorShape for Array {
    fn shape(&self) -> &[usize] {
        self.shape()
    }
    fn reshape(self, shape: &[usize]) -> Result<Self> {
        self.try_reshape(shape)
    }
    fn host_values(&self) -> Result<Vec<f32>> {
        self.to_vec()
    }
}

#[derive(Clone)]
pub(crate) struct HeaderTensor {
    shape: Vec<usize>,
    dtype: Dtype,
}

impl TensorShape for HeaderTensor {
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn reshape(mut self, shape: &[usize]) -> Result<Self> {
        debug_assert_eq!(self.shape.iter().product::<usize>(), shape.iter().product());
        self.shape = shape.to_vec();
        Ok(self)
    }
    fn host_values(&self) -> Result<Vec<f32>> {
        Ok(Vec::new())
    }
}

pub(crate) trait LinearShape {
    fn in_features(&self) -> usize;
    fn out_features(&self) -> usize;
}

impl LinearShape for Linear {
    fn in_features(&self) -> usize {
        self.in_features()
    }
    fn out_features(&self) -> usize {
        self.out_features()
    }
}

pub(crate) struct HeaderLinear {
    shape: [usize; 2],
    dense_dtype: Option<Dtype>,
}

impl LinearShape for HeaderLinear {
    fn in_features(&self) -> usize {
        self.shape[1]
    }
    fn out_features(&self) -> usize {
        self.shape[0]
    }
}

pub(crate) trait ProjectorWeights {
    type Tensor: TensorShape;
    type Linear: LinearShape;

    fn header(&self) -> &Header;
    fn info(&self, name: &str) -> Option<&TensorInfo>;
    fn tensor_data(&self, info: &TensorInfo, f32: bool) -> Result<Self::Tensor>;
    fn quantized(
        &self,
        info: &TensorInfo,
        format: GgufFormat,
        shape: [usize; 2],
        bias: Option<Self::Tensor>,
    ) -> Result<Self::Linear>;
    fn dense(&self, w: Self::Tensor, bias: Option<Self::Tensor>) -> Self::Linear;
    fn widen_dense(&self, layer: Self::Linear) -> Result<Self::Linear>;
    fn generated(
        &self,
        shape: &[usize],
        build: impl FnOnce() -> Result<Array>,
    ) -> Result<Self::Tensor>;
    fn generated_pair(
        &self,
        shape: &[usize],
        build: impl FnOnce() -> Result<(Array, Array)>,
    ) -> Result<(Self::Tensor, Self::Tensor)>;
    fn transform(
        &self,
        tensor: Self::Tensor,
        shape: &[usize],
        build: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Self::Tensor>;

    fn has(&self, name: &str) -> bool {
        self.info(name).is_some()
    }

    fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.info(name)
            .ok_or_else(|| Error::Format(format!("mmproj: missing tensor {name}")))
    }

    fn tensor(&self, name: &str) -> Result<Self::Tensor> {
        self.float_tensor(name, false)
    }
    fn tensor_f32(&self, name: &str) -> Result<Self::Tensor> {
        self.float_tensor(name, true)
    }

    fn float_tensor(&self, name: &str, f32: bool) -> Result<Self::Tensor> {
        let info = self.tensor_info(name)?;
        if info.ty.dtype().is_none() {
            return Err(Error::Unsupported(format!(
                "GGUF tensor {name:?} is {}: only F32, F16 and BF16 tensors become arrays",
                info.ty.name()
            )));
        }
        self.tensor_data(info, f32)
    }

    fn linear(&self, name: &str, with_bias: bool) -> Result<Self::Linear> {
        let wname = format!("{name}.weight");
        let info = self.tensor_info(&wname)?;
        let shape = info.shape();
        let &[out, input] = shape.as_slice() else {
            return Err(Error::Format(format!(
                "mmproj: {wname} has shape {shape:?}, expected a matrix"
            )));
        };
        let bias = if with_bias {
            let b = self.tensor_f32(&format!("{name}.bias"))?;
            if b.shape() != [out] {
                return Err(Error::Format(format!(
                    "mmproj: {name}.bias has shape {:?}, expected [{out}]",
                    b.shape()
                )));
            }
            Some(b)
        } else {
            None
        };
        if info.ty.dtype().is_some() {
            return Ok(self.dense(self.tensor_data(info, false)?, bias));
        }
        let fmt = GgufFormat::from_ggml_type(info.ty.id()).ok_or_else(|| {
            Error::Unsupported(format!(
                "mmproj tensor {wname} has unsupported type {}",
                info.ty.name()
            ))
        })?;
        self.quantized(info, fmt, [out, input], bias)
    }

    fn linear_opt_bias(&self, name: &str) -> Result<Self::Linear> {
        self.linear(name, self.has(&format!("{name}.bias")))
    }
}

pub(crate) struct HeaderWeights<'a> {
    header: &'a Header,
    tensors: HashMap<&'a str, &'a TensorInfo>,
    bytes: Cell<u64>,
}

fn payload_bytes(shape: &[usize], element_bytes: usize) -> u64 {
    shape.iter().fold(element_bytes as u64, |bytes, &dim| bytes.saturating_mul(dim as u64))
}

impl<'a> HeaderWeights<'a> {
    pub(crate) fn new(header: &'a Header) -> Self {
        Self {
            header,
            tensors: header
                .tensors
                .iter()
                .map(|t| (t.name.as_str(), t))
                .collect(),
            bytes: Cell::new(0),
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.get()
    }

    fn add_bytes(&self, bytes: u64) {
        self.bytes.set(self.bytes.get().saturating_add(bytes));
    }

    fn generated_f32(&self, shape: &[usize]) -> HeaderTensor {
        self.add_bytes(payload_bytes(shape, Dtype::F32.size()));
        HeaderTensor { shape: shape.to_vec(), dtype: Dtype::F32 }
    }
}

impl ProjectorWeights for HeaderWeights<'_> {
    type Tensor = HeaderTensor;
    type Linear = HeaderLinear;

    fn header(&self) -> &Header {
        self.header
    }
    fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name).copied()
    }
    fn tensor_data(&self, info: &TensorInfo, f32: bool) -> Result<Self::Tensor> {
        let stored = info.ty.dtype().ok_or_else(|| Error::Unsupported(format!("mmproj: {} is not a dense float tensor", info.name)))?;
        let dtype = if f32 { Dtype::F32 } else { stored };
        let shape = info.shape();
        self.add_bytes(payload_bytes(&shape, dtype.size()));
        Ok(HeaderTensor { shape, dtype })
    }
    fn quantized(
        &self,
        info: &TensorInfo,
        _: GgufFormat,
        shape: [usize; 2],
        _: Option<Self::Tensor>,
    ) -> Result<Self::Linear> {
        self.add_bytes(info.nbytes as u64);
        Ok(HeaderLinear { shape, dense_dtype: None })
    }
    fn dense(&self, w: Self::Tensor, _: Option<Self::Tensor>) -> Self::Linear {
        HeaderLinear { shape: [w.shape[0], w.shape[1]], dense_dtype: Some(w.dtype) }
    }
    fn widen_dense(&self, mut layer: Self::Linear) -> Result<Self::Linear> {
        if let Some(dtype) = layer.dense_dtype {
            self.add_bytes(payload_bytes(&layer.shape, Dtype::F32.size() - dtype.size()));
            layer.dense_dtype = Some(Dtype::F32);
        }
        Ok(layer)
    }
    fn generated(
        &self,
        shape: &[usize],
        _: impl FnOnce() -> Result<Array>,
    ) -> Result<Self::Tensor> {
        Ok(self.generated_f32(shape))
    }
    fn generated_pair(
        &self,
        shape: &[usize],
        _: impl FnOnce() -> Result<(Array, Array)>,
    ) -> Result<(Self::Tensor, Self::Tensor)> {
        Ok((self.generated_f32(shape), self.generated_f32(shape)))
    }
    fn transform(
        &self,
        tensor: Self::Tensor,
        shape: &[usize],
        _: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Self::Tensor> {
        // Projector transforms preserve the element count and dtype, as in MappedWeights.
        tensor.reshape(shape)
    }
}

/// Materializes the same layout checked by `HeaderWeights`, tracking the loaded tensor payload.
pub(crate) struct MappedWeights<'a> {
    gguf: &'a Gguf,
    bytes: Cell<u64>,
}

impl<'a> MappedWeights<'a> {
    pub(crate) fn new(gguf: &'a Gguf) -> Self {
        Self {
            gguf,
            bytes: Cell::new(0),
        }
    }
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.get()
    }

    fn add_bytes(&self, bytes: usize) {
        self.bytes
            .set(self.bytes.get().saturating_add(bytes as u64));
    }
}

impl ProjectorWeights for MappedWeights<'_> {
    type Tensor = Array;
    type Linear = Linear;

    fn header(&self) -> &Header {
        self.gguf.header()
    }
    fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.gguf.info(name)
    }
    fn tensor_data(&self, info: &TensorInfo, f32: bool) -> Result<Array> {
        let a = self.gguf.array(&info.name)?;
        let a = if f32 && a.dtype() != Dtype::F32 {
            a.try_astype(Dtype::F32)?
        } else {
            a
        };
        self.add_bytes(a.size() * a.dtype().size());
        Ok(a)
    }
    fn quantized(
        &self,
        info: &TensorInfo,
        format: GgufFormat,
        shape: [usize; 2],
        bias: Option<Array>,
    ) -> Result<Linear> {
        let w = self.gguf.gguf_weight(&info.name, format, &shape)?;
        self.add_bytes(info.nbytes);
        Ok(Linear::Gguf { w, bias })
    }
    fn dense(&self, w: Array, bias: Option<Array>) -> Linear {
        Linear::Dense { w, bias }
    }
    fn widen_dense(&self, layer: Linear) -> Result<Linear> {
        match layer {
            Linear::Dense { w, bias } if w.dtype() != Dtype::F32 => {
                self.add_bytes(w.size() * (Dtype::F32.size() - w.dtype().size()));
                Ok(Linear::Dense {
                    w: w.try_astype(Dtype::F32)?,
                    bias,
                })
            }
            other => Ok(other),
        }
    }
    fn generated(&self, _: &[usize], build: impl FnOnce() -> Result<Array>) -> Result<Array> {
        let array = build()?;
        self.add_bytes(array.size() * array.dtype().size());
        Ok(array)
    }
    fn generated_pair(
        &self,
        _: &[usize],
        build: impl FnOnce() -> Result<(Array, Array)>,
    ) -> Result<(Array, Array)> {
        let (a, b) = build()?;
        self.add_bytes(a.size() * a.dtype().size());
        self.add_bytes(b.size() * b.dtype().size());
        Ok((a, b))
    }
    fn transform(
        &self,
        tensor: Array,
        _: &[usize],
        build: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        build(tensor)
    }
}
