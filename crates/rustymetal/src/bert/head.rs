//! Cross-encoder classification head. Separate from SentenceTransformers `dense_head`.
//!
//! BERT (`BertArch::Bert`): `{prefix}pooler.dense` on `h[0]`, then `nn::activations::tanh_f32`,
//! then top-level `classifier` (`hidden → 1`). RoBERTa / XLM-R: `classifier.dense`,
//! `tanh_f32`, `classifier.out_proj`. The public score is `linear::sigmoid_f32` of that
//! one logit. No dropout. `num_labels != 1` is refused. Other encoder families have no head.

use super::{BertArch, BertConfig, BertModel};
use crate::nn::{Linear, Weights};
use crate::{Array, Dtype, Error, Result};

/// The two linears of a cross-encoder head. Not the embedding `dense_head`.
#[derive(Clone)]
pub enum ClassHead {
    /// `pooler.dense` then `classifier`.
    Bert { pooler: Linear, classifier: Linear },
    /// `classifier.dense` then `classifier.out_proj`.
    Roberta { dense: Linear, out_proj: Linear },
}

pub(super) fn load_class_head(config: &BertConfig, w: &Weights, prefix: &str) -> Result<Option<ClassHead>> {
    let (first_name, second_name, bert) = match config.arch {
        BertArch::Bert => (format!("{prefix}pooler.dense"), "classifier".to_string(), true),
        BertArch::Roberta => ("classifier.dense".to_string(), "classifier.out_proj".to_string(), false),
        _ => return Ok(None),
    };
    let has = |name: &str| w.contains(&format!("{name}.weight"));
    if !has(&first_name) || !has(&second_name) {
        return Ok(None);
    }
    if let Some(n) = config.num_labels
        && n != 1
    {
        return Err(Error::Unsupported(format!("classification num_labels {n} != 1")));
    }
    let quant = config.quantization.as_ref();
    let first = Linear::load(w, &first_name, quant)?;
    let second = Linear::load(w, &second_name, quant)?;
    if second.out_features() != 1 {
        return Err(Error::Unsupported(format!(
            "classification num_labels {} != 1",
            second.out_features()
        )));
    }
    let h = config.hidden_size;
    if first.in_features() != h || first.out_features() != h || second.in_features() != h {
        return Err(Error::Format(format!(
            "classification head shapes {}x{} and {}x{}, expected {h}x{h} and 1x{h}",
            first.out_features(),
            first.in_features(),
            second.out_features(),
            second.in_features()
        )));
    }
    Ok(Some(if bert {
        ClassHead::Bert { pooler: first, classifier: second }
    } else {
        ClassHead::Roberta { dense: first, out_proj: second }
    }))
}

fn as_f32(x: &Array) -> Result<Array> {
    if x.dtype() == Dtype::F32 { Ok(x.clone()) } else { x.try_astype(Dtype::F32) }
}

/// `sigmoid_f32(second(tanh_f32(first(h0))))` with both linears and `h0` in f32.
pub(super) fn score_f32(h0: &Array, first: &Linear, second: &Linear) -> Result<f32> {
    let hidden = as_f32(&first.forward(&as_f32(h0)?)?)?;
    let activated = crate::nn::activations::tanh_f32(&hidden)?;
    let logit = as_f32(&second.forward(&activated)?)?;
    let score = crate::linear::sigmoid_f32(&logit)?;
    let values = score.to_vec()?;
    if values.len() != 1 || !values[0].is_finite() {
        return Err(Error::Internal("classification score was not one finite value".into()));
    }
    Ok(values[0])
}

impl BertModel {
    /// `true` when a one-label cross-encoder head was loaded.
    pub fn has_class_head(&self) -> bool {
        self.class_head.is_some()
    }

    /// Relevance probability in `[0, 1]` for one already-encoded pair.
    pub fn relevance_score(&self, tokens: &[u32], token_type_ids: &[u32]) -> Result<f32> {
        let Some(head) = &self.class_head else {
            return Err(Error::Unsupported("encoder has no classification head".into()));
        };
        let hidden = self.forward_with_types(tokens, Some(token_type_ids))?;
        let h0 = hidden.try_slice(0, 0, 1)?;
        let (first, second) = match head.as_ref() {
            ClassHead::Bert { pooler, classifier } => (pooler, classifier),
            ClassHead::Roberta { dense, out_proj } => (dense, out_proj),
        };
        score_f32(&h0, first, second)
    }
}
