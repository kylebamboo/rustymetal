//! Trait abstraction for weight-space patching (WSP) of bidirectional encoder models, keeping
//! `wsp` decoupled from concrete encoder modules (zero new module edges / zero SCC growth).

use super::{Linear, Projections};
use crate::gguf::{Gguf, Header, Value};
use crate::{Array, Dtype, Result};

/// Encoder family classification for WSP admission, pullback, and GGUF export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderWspArch {
    Bert,
    Gemma,
    T5,
}

/// Editable 2-D dense projection inside an encoder transformer layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderWspTargetKind {
    AttnOut,
    DenseMlp,
}

/// Model surface required by `crate::wsp::EncoderEditSession` and encoder GGUF CoW export.
pub trait EncoderWspModel {
    fn wsp_arch(&self) -> EncoderWspArch;
    fn wsp_arch_name(&self) -> &'static str;
    fn wsp_num_layers(&self) -> usize;
    fn wsp_hidden_size(&self) -> usize;
    fn wsp_num_heads(&self) -> usize;
    fn wsp_head_dim(&self) -> usize;
    fn wsp_target_linear(&self, layer: usize, kind: EncoderWspTargetKind) -> Result<(&Linear, Option<Dtype>)>;
    fn wsp_target_weight_mut(&mut self, layer: usize, kind: EncoderWspTargetKind) -> Option<&mut Array>;
    fn wsp_post_norm(&self, layer: usize, kind: EncoderWspTargetKind) -> Result<Option<&Array>>;
    fn wsp_collect_arrays(&self, out: &mut Vec<Array>);
    fn wsp_probe_layer_exact(&self, tokens: &[u32], layer: usize) -> Result<(Array, Array, Array, Array)>;
    fn wsp_gguf_provenance(&self) -> Option<[u8; 32]>;
    fn wsp_target_gguf_type_id(&self, layer: usize, kind: EncoderWspTargetKind) -> Option<u32>;
}

/// Stream a canonical, zero-`mmap` header-only GGUF provenance preimage (metadata + sorted
/// `(name, ggml_type_id, dims, offset, nbytes)` table + `data_start`) into `feed`.
pub(crate) fn feed_gguf_header_provenance(hdr: &Header, mut feed: impl FnMut(&[u8])) {
    feed(b"rustymetal-enc-gguf-v1\0");
    feed(&(hdr.data_start as u64).to_le_bytes());
    let mut meta: Vec<(&str, &Value)> = hdr.metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    meta.sort_by_key(|&(k, _)| k);
    feed(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        feed(&(k.len() as u64).to_le_bytes());
        feed(k.as_bytes());
        match v {
            Value::F32(x) => { feed(b"f32:"); feed(&x.to_bits().to_le_bytes()); }
            Value::F64(x) => { feed(b"f64:"); feed(&x.to_bits().to_le_bytes()); }
            other => { let s = format!("{other:?}"); feed(&(s.len() as u64).to_le_bytes()); feed(s.as_bytes()); }
        }
    }
    let mut tensors: Vec<_> = hdr.tensors.iter().collect();
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    feed(&(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        feed(&(t.name.len() as u64).to_le_bytes());
        feed(t.name.as_bytes());
        feed(&t.ty.id().to_le_bytes());
        feed(&(t.dims.len() as u64).to_le_bytes());
        for &d in &t.dims { feed(&(d as u64).to_le_bytes()); }
        feed(&(t.offset as u64).to_le_bytes());
        feed(&(t.nbytes as u64).to_le_bytes());
    }
}
pub(crate) fn feed_gguf_provenance(g: &Gguf, feed: impl FnMut(&[u8])) { feed_gguf_header_provenance(g.header(), feed); }

pub(crate) fn push_linear_arrays(lin: &Linear, out: &mut Vec<Array>) {
    match lin {
        Linear::Dense { w, bias } => {
            out.push(w.clone());
            if let Some(b) = bias { out.push(b.clone()); }
        }
        Linear::Quantized { wq, scales, biases, bias, .. } => {
            out.push(wq.clone());
            out.push(scales.clone());
            out.push(biases.clone());
            if let Some(b) = bias { out.push(b.clone()); }
        }
        Linear::Gguf { w, bias } => {
            let (q, m) = w.planes();
            out.push(q.clone());
            out.push(m.clone());
            if let Some(b) = bias { out.push(b.clone()); }
        }
    }
}

pub(crate) fn push_proj_arrays(p: &Projections, out: &mut Vec<Array>) {
    match p {
        Projections::Separate(v) => { for lin in v { push_linear_arrays(lin, out); } }
        Projections::Fused { layer, .. } => push_linear_arrays(layer, out),
        Projections::Grouped { groups, .. } => { for (lin, _) in groups { push_linear_arrays(lin, out); } }
    }
}
