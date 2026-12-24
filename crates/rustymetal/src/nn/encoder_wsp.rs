//! Trait abstraction for weight-space patching (WSP) of bidirectional encoder models, keeping
//! `wsp` decoupled from concrete encoder modules (zero new module edges / zero SCC growth).

use super::{Linear, Projections};
use crate::{Array, Dtype, Result};

/// Encoder family classification for WSP admission, pullback, and GGUF export.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderWspArch {
    /// Post-LayerNorm / biased BERT family (refused fail-closed by WSP).
    Bert,
    /// Bidirectional EmbeddingGemma (`gemma-embedding` / `gemma3_text`, 4-norm sandwich).
    Gemma,
    /// T5 bidirectional encoder (`t5encoder` / `t5`, pre-norm linear residual + `F16` promotion).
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

    /// Resolve the linear projection `(linear, orig_on_disk_dtype)` at `(layer, kind)`.
    fn wsp_target_linear(
        &self,
        layer: usize,
        kind: EncoderWspTargetKind,
    ) -> Result<(&Linear, Option<Dtype>)>;

    /// Mutable access to the weight `Array` of a `Linear::Dense` target for detaching mapped weights.
    fn wsp_target_weight_mut(&mut self, layer: usize, kind: EncoderWspTargetKind) -> Option<&mut Array>;

    /// Post-norm weight array (`post_attention_norm` / `post_ffw_norm`) on 4-norm sandwich encoders
    /// (`Gemma`); `None` on linear pre-norm encoders (`T5`).
    fn wsp_post_norm(&self, layer: usize, kind: EncoderWspTargetKind) -> Result<Option<&Array>>;

    /// Collect every `Array` owned by the model for `Arc<Storage>` exclusivity & param accounting.
    fn wsp_collect_arrays(&self, out: &mut Vec<Array>);

    /// Exact (`ExecMode::Exact`, `0-ULP` GPU == CPU) layer activation and residual taps at `layer`.
    fn wsp_probe_layer_exact(&self, tokens: &[u32], layer: usize) -> Result<(Array, Array, Array, Array)>;
}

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
        Projections::Separate(v) => {
            for lin in v { push_linear_arrays(lin, out); }
        }
        Projections::Fused { layer, .. } => push_linear_arrays(layer, out),
        Projections::Grouped { groups, .. } => {
            for (lin, _) in groups { push_linear_arrays(lin, out); }
        }
    }
}
