use super::Linear;
use crate::gguf::HostEmbedTable;
use crate::{Array, Device, Error, Result};

#[derive(Clone)]
enum EmbeddingWeight {
    Device(Linear),
    Host(HostEmbedTable),
}

/// Token embedding table (dense or quantised). A resident table can serve as a tied projection.
#[derive(Clone)]
pub struct Embedding {
    weight: EmbeddingWeight,
    f32_out: bool,
}

impl Embedding {
    pub(crate) fn device(weight: Linear, f32_out: bool) -> Self {
        Self {
            weight: EmbeddingWeight::Device(weight),
            f32_out,
        }
    }

    pub(crate) fn host(table: HostEmbedTable, f32_out: bool) -> Self {
        Self {
            weight: EmbeddingWeight::Host(table),
            f32_out,
        }
    }

    /// The resident table as a linear layer.
    ///
    /// # Panics
    /// Panics for a host-offloaded table. Use [`Self::resident_linear`] for either placement.
    pub fn linear(&self) -> &Linear {
        match &self.weight {
            EmbeddingWeight::Device(weight) => weight,
            EmbeddingWeight::Host(_) => {
                panic!("host-offloaded embed_tokens has no resident linear weight")
            }
        }
    }

    /// The table as a layer when its weights are device-resident.
    pub fn resident_linear(&self) -> Option<&Linear> {
        match &self.weight {
            EmbeddingWeight::Device(weight) => Some(weight),
            EmbeddingWeight::Host(_) => None,
        }
    }

    /// True when token rows are gathered from a host-only table.
    pub fn is_host_offloaded(&self) -> bool {
        matches!(&self.weight, EmbeddingWeight::Host(_))
    }

    pub(crate) fn resident_linear_mut(&mut self) -> Option<&mut Linear> {
        match &mut self.weight {
            EmbeddingWeight::Device(weight) => Some(weight),
            EmbeddingWeight::Host(_) => None,
        }
    }

    pub(crate) fn shape(&self) -> [usize; 2] {
        match &self.weight {
            EmbeddingWeight::Device(weight) => [weight.out_features(), weight.in_features()],
            EmbeddingWeight::Host(table) => [table.rows, table.cols],
        }
    }

    pub(crate) fn activation_dtype(&self) -> crate::Dtype {
        match &self.weight {
            EmbeddingWeight::Device(weight) => crate::linear::activation_dtype(weight),
            EmbeddingWeight::Host(table) => table.dtype(),
        }
    }

    pub(crate) fn host_owned_bytes(&self) -> usize {
        match &self.weight {
            EmbeddingWeight::Device(_) => 0,
            EmbeddingWeight::Host(table) => table.owned_bytes(),
        }
    }

    pub(crate) fn set_f32_out(&mut self) {
        self.f32_out = true;
    }

    /// Rows for `tokens` (all must be < vocab size), shape [T, D].
    pub fn forward(&self, tokens: &[u32], device: Device) -> Result<Array> {
        let [v, _] = self.shape();
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= v) {
            return Err(Error::InvalidArgument(format!(
                "token id {t} >= vocabulary size {v}"
            )));
        }
        let linear = match &self.weight {
            EmbeddingWeight::Host(table) => return table.forward(tokens, self.f32_out, device),
            EmbeddingWeight::Device(linear) => linear,
        };
        let idx = Array::from_indices(tokens, &[tokens.len()], device)?;
        match linear {
            Linear::Dense { w, .. } => {
                let rows = w.try_take_rows(&idx)?;
                if self.f32_out && rows.dtype() != crate::Dtype::F32 {
                    rows.try_astype(crate::Dtype::F32)
                } else {
                    Ok(rows)
                }
            }
            Linear::Quantized {
                wq,
                scales,
                biases,
                group,
                bits,
                ..
            } => {
                let rows = Array::try_dequantize(
                    &wq.try_take_rows(&idx)?,
                    &scales.try_take_rows(&idx)?,
                    &biases.try_take_rows(&idx)?,
                    *group,
                    *bits,
                )?;
                if self.f32_out && rows.dtype() != crate::Dtype::F32 {
                    rows.try_astype(crate::Dtype::F32)
                } else {
                    Ok(rows)
                }
            }
            // GGUF tables: gather the quantised rows, dequantise to f32 (the activation dtype
            // of GGUF models with a quantised embedding, as in the GGUF reference)
            Linear::Gguf { w, .. } => w.try_take_rows(&idx)?.try_dequantize(crate::Dtype::F32),
        }
    }
}
