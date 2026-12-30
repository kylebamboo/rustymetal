//! Internal target resolution, exclusivity proof, `EncoderFingerprint`, and 4-norm pullback
//! helpers for [`super::EncoderEditSession`] (decoupled from concrete encoder modules via
//! [`EncoderWspModel`]).

use super::super::mutate::{RawColumnBits, RawSliceBits};
use super::super::ops::{ColumnTarget, TargetKey, normalize_f64};
use crate::alloc::Storage;
use crate::array::NodeIds;
use crate::nn::{EncoderWspArch, EncoderWspModel, EncoderWspTargetKind, Linear};
use crate::{Array, Dtype, Error, Result};
use std::collections::HashSet;
use std::sync::Arc;

pub(super) const MAPPED_ENCODER_ERR: &str = "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_encoder_targets before EncoderEditSession::new)";
pub(super) const GEMMA_PROJECT_ERR: &str = "wsp-encoder: residual-direction projection on Gemma 4-norm sandwich encoders requires input-dependent RMSNorm Jacobian pullback (use ScaleColumns, ScaleAttentionHead, or AddLowRank)";
pub(super) const GEMMA_ADD_RANK1_ERR: &str = "wsp-encoder: AddRank1 on Gemma 4-norm sandwich encoders is refused (use precomputed AddLowRank instead)";

pub(super) fn bert_refusal_err<M: EncoderWspModel>(model: &M) -> Error {
    Error::Unsupported(format!(
        "wsp-encoder: post-LayerNorm encoder ({}) is refused (residual stream is not linear)",
        model.wsp_arch_name()
    ))
}

#[derive(Clone)]
pub(super) struct EncoderFingerprint {
    node_ids: NodeIds,
    pub(super) arch: EncoderWspArch,
    pub(super) num_layers: usize,
    pub(super) hidden_size: usize,
}

impl EncoderFingerprint {
    pub(super) fn of<M: EncoderWspModel>(model: &M) -> Result<Self> {
        let arch = model.wsp_arch();
        if arch == EncoderWspArch::Bert {
            return Err(bert_refusal_err(model));
        }
        let num_layers = model.wsp_num_layers();
        let mut arrays: Vec<&Array> = Vec::new();
        for l in 0..num_layers {
            for kind in [EncoderWspTargetKind::AttnOut, EncoderWspTargetKind::DenseMlp] {
                if let Ok((Linear::Dense { w, .. }, _)) = model.wsp_target_linear(l, kind) {
                    arrays.push(w);
                }
                if let Ok(Some(pn)) = model.wsp_post_norm(l, kind) {
                    arrays.push(pn);
                }
            }
        }
        Ok(Self {
            node_ids: NodeIds::of(arrays),
            arch,
            num_layers,
            hidden_size: model.wsp_hidden_size(),
        })
    }

    pub(super) fn matches<M: EncoderWspModel>(&self, model: &M) -> bool {
        let Ok(cur) = Self::of(model) else { return false };
        self.arch == cur.arch
            && self.num_layers == cur.num_layers
            && self.hidden_size == cur.hidden_size
            && self.node_ids == cur.node_ids
    }
}

fn pending_depends_on_mapped_file(a: &Array) -> bool {
    let mut stack = vec![a.clone()];
    let mut seen = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur.ptr_id()) {
            continue;
        }
        if let Some((_, ins)) = cur.pending() {
            stack.extend(ins);
        } else if let Some(s) = cur.storage()
            && s.is_immutable_backing()
        {
            return true;
        }
    }
    false
}

/// Pre-mutation ownership proof for an encoder weight `Array`: materialized float row-major,
/// `ref_count() == 1`, non-file-mapped storage, and `Arc::strong_count == internal_refs + 1`.
pub(super) fn check_encoder_exclusivity<M: EncoderWspModel>(model: &M, w: &Array) -> Result<Arc<Storage>> {
    if !w.dtype().is_float() {
        return Err(Error::Unsupported(format!(
            "WSP in-place edit requires a float weight, got {:?}",
            w.dtype()
        )));
    }
    if !w.is_row_major() {
        return Err(Error::Unsupported(
            "WSP in-place edit requires a row-major weight array".into(),
        ));
    }
    if w.ref_count() != 1 {
        return Err(Error::Unsupported(format!(
            "WSP in-place edit refused: target weight Array is shared externally (ref_count = {}, expected 1)",
            w.ref_count()
        )));
    }
    let target_storage = match w.storage() {
        Some(s) => s,
        None if pending_depends_on_mapped_file(w) => {
            return Err(Error::Unsupported(MAPPED_ENCODER_ERR.into()));
        }
        None => {
            return Err(Error::Unsupported(
                "WSP in-place edit requires a materialized (State::Ready) weight".into(),
            ));
        }
    };
    if target_storage.is_immutable_backing() {
        return Err(Error::Unsupported(MAPPED_ENCODER_ERR.into()));
    }

    let mut seen_nodes = HashSet::new();
    let mut internal_refs = 0usize;
    let mut stack = Vec::new();
    model.wsp_collect_arrays(&mut stack);
    while let Some(a) = stack.pop() {
        if !seen_nodes.insert(a.ptr_id()) {
            continue;
        }
        if let Some((_, ins)) = a.pending() {
            stack.extend(ins);
        } else if let Some(s) = a.storage()
            && Arc::ptr_eq(&s, &target_storage)
        {
            internal_refs += 1;
        }
    }

    let strong = Arc::strong_count(&target_storage);
    if strong != internal_refs + 1 {
        return Err(Error::Unsupported(format!(
            "WSP in-place edit refused: weight Storage is shared externally (strong_count = {}, model internal_refs = {}); detach or drop external clones before editing",
            strong.saturating_sub(1),
            internal_refs
        )));
    }
    Ok(target_storage)
}

pub(super) fn has_any_float_encoder_target<M: EncoderWspModel>(model: &M) -> bool {
    if model.wsp_arch() == EncoderWspArch::Bert {
        return false;
    }
    for l in 0..model.wsp_num_layers() {
        for kind in [EncoderWspTargetKind::AttnOut, EncoderWspTargetKind::DenseMlp] {
            if let Ok((Linear::Dense { w, .. }, _)) = model.wsp_target_linear(l, kind)
                && w.dtype().is_float()
            {
                return true;
            }
        }
    }
    false
}

pub(super) fn to_encoder_kind<M: EncoderWspModel>(
    model: &M,
    target: ColumnTarget,
) -> Result<EncoderWspTargetKind> {
    match target {
        ColumnTarget::AttnOut => Ok(EncoderWspTargetKind::AttnOut),
        ColumnTarget::DenseMlp => Ok(EncoderWspTargetKind::DenseMlp),
        other => Err(Error::Unsupported(format!(
            "wsp-encoder: target {other:?} is unsupported on {}",
            model.wsp_arch_name()
        ))),
    }
}

/// Resolve `(layer, target)` to `(w, rows, in_features, key, orig_src_dtype)`.
pub(super) fn resolve_encoder_target<M: EncoderWspModel>(
    model: &M,
    layer: usize,
    target: ColumnTarget,
) -> Result<(&Array, usize, usize, TargetKey, Option<Dtype>)> {
    if model.wsp_arch() == EncoderWspArch::Bert {
        return Err(bert_refusal_err(model));
    }
    let kind = to_encoder_kind(model, target)?;
    let (lin, src_dt) = model.wsp_target_linear(layer, kind)?;
    let key = match kind {
        EncoderWspTargetKind::AttnOut => TargetKey::AttnOut(layer),
        EncoderWspTargetKind::DenseMlp => TargetKey::DenseMlp(layer),
    };
    let Linear::Dense { w, bias } = lin else {
        return Err(Error::Unsupported(format!(
            "WSP edit on layer {layer} {target:?} requires Linear::Dense (quantised/GGUF refused)"
        )));
    };
    if let Some(b) = bias {
        let vals = b.try_astype(Dtype::F32)?.to_vec()?;
        if vals.iter().any(|&v| v != 0.0) {
            return Err(Error::Unsupported(format!(
                "WSP edit on layer {layer} {target:?} refused: non-zero Linear::Dense.bias is not yet supported"
            )));
        }
    }
    let &[rows, cols] = w.shape() else {
        return Err(Error::Internal(format!(
            "expected 2-D weight for layer {layer} {target:?}, got {:?}",
            w.shape()
        )));
    };
    Ok((w, rows, cols, key, src_dt))
}

pub(super) fn resolve_encoder_target_by_key<M: EncoderWspModel>(
    model: &M,
    key: TargetKey,
) -> Result<(&Array, usize, usize, Option<Dtype>)> {
    let (w, rows, cols, _, src_dt) = match key {
        TargetKey::AttnOut(l) => resolve_encoder_target(model, l, ColumnTarget::AttnOut)?,
        TargetKey::DenseMlp(l) => resolve_encoder_target(model, l, ColumnTarget::DenseMlp)?,
        other => {
            return Err(Error::Unsupported(format!(
                "wsp-encoder: target key {other:?} is unsupported on encoders"
            )));
        }
    };
    Ok((w, rows, cols, src_dt))
}

/// Resolve residual-stream direction `d_res` for `ProjectColumns`: identity on `T5EncoderModel`
/// (pre-norm linear residual stream), fail-closed on `GemmaEncoderModel` (4-norm sandwich RMSNorm
/// denominator depends on input) and `BERT`.
pub(super) fn encoder_effective_dir_f64<M: EncoderWspModel>(
    model: &M,
    layer: usize,
    target: ColumnTarget,
    d_res: &[f64],
) -> Result<Vec<f64>> {
    match model.wsp_arch() {
        EncoderWspArch::Bert => return Err(bert_refusal_err(model)),
        EncoderWspArch::Gemma => return Err(Error::Unsupported(GEMMA_PROJECT_ERR.into())),
        EncoderWspArch::T5 => {}
    }
    let d_model = model.wsp_hidden_size();
    if d_res.len() != d_model {
        return Err(Error::InvalidArgument(format!(
            "direction length {} != hidden_size {d_model}",
            d_res.len()
        )));
    }
    let _ = (layer, to_encoder_kind(model, target)?);
    normalize_f64(d_res)
}

pub(super) fn count_encoder_params<M: EncoderWspModel>(model: &M) -> u64 {
    let mut arrays = Vec::new();
    model.wsp_collect_arrays(&mut arrays);
    let mut seen = HashSet::new();
    let mut total = 0u64;
    for a in arrays {
        if seen.insert(a.ptr_id()) {
            total = total.saturating_add(a.size() as u64);
        }
    }
    total
}

/// Patch any already-saved per-column pre-frame backups for `key` into a newly captured
/// `RawSliceBits` so the slice snapshot holds exact pre-frame bits of every column.
pub(super) fn patch_saved_cols_into_slice(
    slice: &mut RawSliceBits,
    saved_cols: &[(TargetKey, usize, RawColumnBits)],
    key: TargetKey,
    rows: usize,
    in_features: usize,
) {
    for (k, col, orig) in saved_cols {
        if *k != key || *col >= in_features {
            continue;
        }
        match (&mut *slice, orig) {
            (RawSliceBits::U32(s), RawColumnBits::U32(c)) => {
                for (r, &v) in c.iter().enumerate().take(rows) {
                    s[r * in_features + *col] = v;
                }
            }
            (RawSliceBits::U16(s), RawColumnBits::U16(c)) => {
                for (r, &v) in c.iter().enumerate().take(rows) {
                    s[r * in_features + *col] = v;
                }
            }
            _ => {}
        }
    }
}
