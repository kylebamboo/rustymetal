//! MiniCPM5-MoE (`general.architecture = "minicpm5_moe"`): the Hugging Face `q_proj` holds `[query | gate]`
//! rows per head; the converter splits it into `attn_q` and `attn_gate`. The loader joins them back
//! (whole rows, so exact for any block format) so the generic gated-attention path runs them.

use super::Gguf;
use crate::nn::Config;
use crate::{Array, Dtype, Error, GgufFormat, GgufWeight, Result};
use std::collections::HashMap;

impl Gguf {
    /// A missing gate is valid only when explicitly declared for this layer.
    pub(super) fn folded_attention_gates(&self, arch: &str, layers: usize) -> Result<Vec<bool>> {
        let key = format!("{arch}.attention.attn_gate_folded");
        let folded = match self.get(&key) {
            None => vec![false; layers],
            Some(v) => v.as_array().and_then(|a| a.as_bools()).filter(|a| a.len() == layers)
                .ok_or_else(|| Error::Format(format!("{key}: expected {layers} booleans")))?.to_vec(),
        };
        for (i, &folded) in folded.iter().enumerate() {
            let name = format!("blk.{i}.attn_gate.weight");
            if folded {
                if self.info(&name).is_some() {
                    return Err(Error::Format(format!("{key}: folded layer {i} still contains {name}")));
                }
            } else {
                self.need(&name)?;
            }
        }
        Ok(folded)
    }

    /// For every layer: `model.layers.{i}.self_attn.q_proj.weight` = per head the `head_dim` rows of
    /// `blk.{i}.attn_q.weight` followed by the same rows of `blk.{i}.attn_gate.weight`.
    pub(super) fn load_minicpm5_qgate(&self, c: &Config, act: Dtype, arrays: &mut HashMap<String, Array>, quantised: &mut HashMap<String, GgufWeight>) -> Result<Vec<bool>> {
        let folded = self.folded_attention_gates("minicpm5_moe", c.num_layers)?;
        let (h, hd) = (c.num_heads, c.head_dim);
        for (i, &folded) in folded.iter().enumerate() {
            let (qn, gn) = (format!("blk.{i}.attn_q.weight"), format!("blk.{i}.attn_gate.weight"));
            let q = self.need(&qn)?;
            let hf = format!("model.layers.{i}.self_attn.q_proj.weight");
            let want = [h * hd, c.hidden_size];
            if folded {
                if q.shape() != want {
                    return Err(Error::Format(format!("{qn}: expected {want:?}, got {:?}", q.shape())));
                }
                if q.ty.dtype().is_some() {
                    arrays.insert(hf, self.array(&qn)?.try_astype(act)?);
                } else {
                    let format = GgufFormat::from_ggml_type(q.ty.id())
                        .ok_or_else(|| Error::Unsupported(format!("GGUF tensor {qn:?} is {}: not a supported quantised type", q.ty.name())))?;
                    self.refuse_tensor_scale(&qn)?;
                    quantised.insert(hf, self.gguf_weight(&qn, format, &want)?);
                }
                continue;
            }
            let g = self.need(&gn)?;
            if q.shape() != want || g.shape() != want || q.ty != g.ty {
                return Err(Error::Format(format!("{qn} / {gn}: expected two {} tensors of {want:?}, got {:?} {} and {:?} {}", q.ty.name(), q.shape(), q.ty.name(), g.shape(), g.ty.name())));
            }
            if q.ty.dtype().is_some() {
                let rows = |n: &str| -> Result<Array> { self.array(n)?.try_astype(act)?.try_reshape(&[h, hd, c.hidden_size]) };
                let joined = Array::try_concatenate(&[&rows(&qn)?, &rows(&gn)?], 1)?;
                arrays.insert(hf, joined.try_reshape(&[2 * h * hd, c.hidden_size])?);
                continue;
            }
            let format = GgufFormat::from_ggml_type(q.ty.id())
                .ok_or_else(|| Error::Unsupported(format!("GGUF tensor {qn:?} is {}: not a supported quantised type", q.ty.name())))?;
            self.refuse_tensor_scale(&qn)?;
            self.refuse_tensor_scale(&gn)?;
            let rb = q.row_bytes();
            let (qr, gr) = (self.tensor_slice(&qn, q.offset, q.offset + q.nbytes)?, self.tensor_slice(&gn, g.offset, g.offset + g.nbytes)?);
            let mut raw = Vec::with_capacity(qr.len() + gr.len());
            for head in 0..h {
                raw.extend_from_slice(&qr[head * hd * rb..(head + 1) * hd * rb]);
                raw.extend_from_slice(&gr[head * hd * rb..(head + 1) * hd * rb]);
            }
            quantised.insert(hf, GgufWeight::from_blocks(&raw, format, &[2 * h * hd, c.hidden_size], self.device)?);
            self.release_tensor_bytes(&qn, q.offset, q.offset + q.nbytes)?;
            self.release_tensor_bytes(&gn, g.offset, g.offset + g.nbytes)?;
        }
        Ok(folded.into_iter().map(|folded| !folded).collect())
    }
}
