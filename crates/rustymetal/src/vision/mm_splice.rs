//! Architecture-neutral multimodal token substitution, projector row splicing, and M-RoPE
//! section validation shared by `vision` (`M3`) and multimodal `M4` decoders.

use super::media::{self, MediaEntry, MediaStore};
use crate::nn::LlamaModel;
use crate::{Array, Device, Error, Result};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;

fn store(model: &LlamaModel) -> Result<&MediaStore> {
    model.media.as_deref().ok_or_else(|| Error::InvalidArgument("image tokens in the prompt, but no vision projector (--mmproj) is loaded".into()))
}

/// `toks` with every media id replaced by its modality's placeholder token.
pub(crate) fn model_tokens<'a>(model: &LlamaModel, toks: &'a [u32]) -> Result<Cow<'a, [u32]>> {
    if !toks.iter().any(|&t| media::is_media(t)) {
        return Ok(Cow::Borrowed(toks));
    }
    let st = store(model)?;
    Ok(Cow::Owned(toks.iter().map(|&t| if media::is_media(t) { st.placeholder_for(t) } else { t }).collect()))
}

pub(crate) struct Entries<'m>(&'m LlamaModel, HashMap<u32, Arc<MediaEntry>>);

impl<'m> Entries<'m> {
    pub(crate) fn new(model: &'m LlamaModel) -> Self {
        Self(model, HashMap::new())
    }

    pub(crate) fn get(&mut self, handle: u32) -> Result<Arc<MediaEntry>> {
        if let Some(e) = self.1.get(&handle) {
            return Ok(e.clone());
        }
        let e = store(self.0)?.get(handle)?;
        self.1.insert(handle, e.clone());
        Ok(e)
    }
}

/// Embedding rows `[toks.len(), hidden]` of `toks` (model dtype): vocabulary rows for text,
/// the image's projector rows for media ids.
pub(crate) fn embed(model: &LlamaModel, toks: &[u32], dev: Device) -> Result<Array> {
    let mapped = model_tokens(model, toks)?;
    let base = model.embed.forward(&mapped, dev)?;
    if matches!(mapped, Cow::Borrowed(_)) {
        return Ok(base);
    }
    splice_rows(model, toks, &base.try_reshape(&[toks.len(), model.config.hidden_size])?)
}

/// `base` (`[toks.len(), hidden]`, rows of the text tokens) with the rows of media ids replaced
/// by the images' projector rows (cast to `base`'s dtype, otherwise unchanged). Every image must
/// be whole in `toks`.
pub(crate) fn splice_rows(model: &LlamaModel, toks: &[u32], base: &Array) -> Result<Array> {
    let dt = base.dtype();
    let d = model.config.hidden_size;
    let mut entries = Entries::new(model);
    let mut parts: Vec<Array> = Vec::new();
    let mut prev = 0;
    for (a, e_end, h) in media::image_runs(toks)? {
        let e = entries.get(h)?;
        let n = e.n_tokens();
        if e_end - a != n {
            return Err(Error::InvalidArgument(format!("an image of {n} tokens has {} in this call (split or truncated)", e_end - a)));
        }
        if e.embeds.shape() != [n, d] {
            return Err(Error::InvalidArgument(format!(
                "image rows {:?} do not match the model width {d} (wrong --mmproj for this model?)",
                e.embeds.shape()
            )));
        }
        if a > prev {
            parts.push(base.try_slice(0, prev, a)?);
        }
        parts.push(if e.embeds.dtype() == dt { e.embeds.clone() } else { e.embeds.try_astype(dt)? });
        prev = e_end;
    }
    if prev < toks.len() {
        parts.push(base.try_slice(0, prev, toks.len())?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)
}

/// Which position axis (0 = t, 1 = h, 2 = w, 3 = none) drives rotary pair `j` under interleaved
/// M-RoPE with `sections` (pairs cycle t, h, w while each section lasts).
pub(crate) fn imrope_axis(j: usize, sections: &[usize; 4]) -> usize {
    let total: usize = sections.iter().sum();
    let s = if total == 0 { j } else { j % total };
    if s % 3 == 1 && s < 3 * sections[1] {
        1
    } else if s % 3 == 2 && s < 3 * sections[2] {
        2
    } else if s % 3 == 0 && s < 3 * sections[0] {
        0
    } else {
        3
    }
}

/// The model's M-RoPE sections, if image positions can use them: every rotary pair must follow
/// the t, h or w axis (a pair on the fourth axis would rotate text rows unlike the 1-D path).
pub(crate) fn check_sections(model: &LlamaModel) -> Result<[usize; 4]> {
    let sections = model
        .qwen4
        .as_ref()
        .and_then(|q| q.config.rope_sections)
        .ok_or_else(|| Error::Unsupported("image positions need the model's M-RoPE sections (rope.dimension_sections)".into()))?;
    let c = &model.config;
    let half = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim) / 2;
    if sections.iter().try_fold(0usize, |a, &x| a.checked_add(x)).is_none_or(|s| s > half) || (0..half).any(|j| imrope_axis(j, &sections) == 3) {
        return Err(Error::Unsupported(format!(
            "image input: rope.dimension_sections {sections:?} leave some of the {half} rotary pairs without a t / h / w axis (not supported)"
        )));
    }
    Ok(sections)
}
