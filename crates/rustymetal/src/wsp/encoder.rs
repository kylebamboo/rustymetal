//! Lifetime-free transactional [`EncoderEditSession`] for bidirectional encoders
//! (`GemmaEncoderModel` with 4-norm sandwich pullback and `T5EncoderModel` with `F16` narrow-back
//! export), with fail-closed `BERT` refusal (`docs/FP_CONTRACT_ENCODERS.md`).

#[path = "encoder_export.rs"]
pub mod encoder_export;
#[path = "encoder_ops.rs"]
mod encoder_ops;

use super::low_rank::{compute_low_rank_col, compute_low_rank_slice, validate_low_rank_factors};
use super::mutate::{
    MAX_UNDO_SLICE_BYTES, RawColumnBits, RawSliceBits, read_column_raw, read_slice_raw,
    write_columns_inplace, write_columns_inplace_checked, write_slice_inplace,
    write_slice_inplace_checked,
};
use super::ops::{
    ColumnTarget, EditOp, TargetKey, compute_projected_col, compute_rank1_col, compute_scaled_col,
    validate_cols,
};
use super::session::{AppliedEdit, DEFAULT_COLLINEARITY_FLOOR};
use crate::nn::{EncoderWspArch, EncoderWspModel, EncoderWspTargetKind, Linear};
use crate::{Array, Error, Result};
use encoder_ops::{
    EncoderFingerprint, bert_refusal_err, check_encoder_exclusivity, count_encoder_params,
    encoder_effective_dir_f64, has_any_float_encoder_target, patch_saved_cols_into_slice,
    resolve_encoder_target, resolve_encoder_target_by_key,
};
use std::collections::{BTreeMap, HashSet};

pub use encoder_export::save_patched_encoder_gguf_cow;

/// Exact (`ExecMode::Exact`, `0-ULP` GPU == CPU) layer activation and residual taps captured from
/// a supported bidirectional encoder (`GemmaEncoderModel` or `T5EncoderModel`).
pub struct EncoderLayerProbe {
    pub attn_o_in: Array,
    pub ffn_down_in: Array,
    pub residual_after_attn: Array,
    pub residual_after_ffn: Array,
}

/// Fail-closed architecture gate for encoder WSP editing. Refuses all `BERT` variants upfront
/// and refuses all-quantized models with no float `F32`/`F16`/`BF16` target tensors.
pub fn check_encoder_wsp_supported<M: EncoderWspModel>(model: &M) -> Result<()> {
    if model.wsp_arch() == EncoderWspArch::Bert {
        return Err(bert_refusal_err(model));
    }
    if !has_any_float_encoder_target(model) {
        return Err(Error::Unsupported(
            "WSP requires at least one float F32/F16/BF16 target tensor; all-quantized GGUF models are not supported".into(),
        ));
    }
    Ok(())
}

/// Capture `ExecMode::Exact` (`0-ULP` GPU == CPU) attention-out, FFN-down, and residual taps at
/// `layer` on a supported encoder (`GemmaEncoderModel` or `T5EncoderModel`). Refuses `BERT`.
pub fn probe_encoder_layer_exact<M: EncoderWspModel>(
    model: &M,
    tokens: &[u32],
    layer: usize,
) -> Result<EncoderLayerProbe> {
    check_encoder_wsp_supported(model)?;
    let (attn_o_in, ffn_down_in, residual_after_attn, residual_after_ffn) =
        model.wsp_probe_layer_exact(tokens, layer)?;
    Ok(EncoderLayerProbe { attn_o_in, ffn_down_in, residual_after_attn, residual_after_ffn })
}

/// Copy any file-mapped or pending float target weights (`o`/`o_proj`, `wo`/`down_proj`) into
/// private unmapped device buffers before [`EncoderEditSession::new`], leaving untouched weights
/// mapped and refusing `BERT` fail-closed. Returns the number of detached tensors.
pub fn detach_mapped_float_encoder_targets<M: EncoderWspModel>(model: &mut M) -> Result<usize> {
    check_encoder_wsp_supported(model)?;
    let mut staged: Vec<(usize, EncoderWspTargetKind, Array)> = Vec::new();
    for l in 0..model.wsp_num_layers() {
        for kind in [EncoderWspTargetKind::AttnOut, EncoderWspTargetKind::DenseMlp] {
            if let Ok((Linear::Dense { w, .. }, _)) = model.wsp_target_linear(l, kind)
                && w.dtype().is_float()
                && (w.is_mapped_weight() || w.storage().is_none() || !w.is_row_major())
            {
                staged.push((l, kind, w.try_copy()?));
            }
        }
    }
    if staged.is_empty() {
        return Ok(0);
    }
    let refs: Vec<&Array> = staged.iter().map(|(_, _, cp)| cp).collect();
    crate::eval(&refs)?;
    let count = staged.len();
    for (l, kind, cp) in staged {
        if let Some(w) = model.wsp_target_weight_mut(l, kind) {
            *w = cp;
        }
    }
    Ok(count)
}

struct EncoderSnapshotFrame {
    saved_cols: Vec<(TargetKey, usize, RawColumnBits)>,
    saved_col_keys: HashSet<(TargetKey, usize)>,
    saved_slices: BTreeMap<TargetKey, RawSliceBits>,
    saved_slice_dims: BTreeMap<TargetKey, (usize, usize)>,
    applied_len_before: usize,
    unique_edited_added: Vec<(TargetKey, usize, u64)>,
}

/// Lifetime-free transactional WSP editing session for [`GemmaEncoderModel`] and
/// [`T5EncoderModel`] with bit-exact (`0-ULP`) LIFO `snapshot()` / `commit()` / `rollback()`.
pub struct EncoderEditSession {
    fingerprint: EncoderFingerprint,
    collinearity_floor: f64,
    frames: Vec<EncoderSnapshotFrame>,
    applied: Vec<AppliedEdit>,
    applied_ops: Vec<EditOp>,
    unique_edited: BTreeMap<(TargetKey, usize), u64>,
    total_model_params: u64,
    undo_slice_cap_bytes: usize,
}

impl EncoderEditSession {
    pub fn new<M: EncoderWspModel>(model: &M) -> Result<Self> {
        Self::with_collinearity_floor(model, DEFAULT_COLLINEARITY_FLOOR)
    }

    pub fn with_collinearity_floor<M: EncoderWspModel>(model: &M, collinearity_floor: f64) -> Result<Self> {
        check_encoder_wsp_supported(model)?;
        if !collinearity_floor.is_finite() || collinearity_floor <= 0.0 || collinearity_floor > 1.0 {
            return Err(Error::InvalidArgument(format!(
                "collinearity_floor must be in (0, 1], got {collinearity_floor}"
            )));
        }
        Ok(Self {
            fingerprint: EncoderFingerprint::of(model)?,
            collinearity_floor,
            frames: Vec::new(),
            applied: Vec::new(),
            applied_ops: Vec::new(),
            unique_edited: BTreeMap::new(),
            total_model_params: count_encoder_params(model),
            undo_slice_cap_bytes: MAX_UNDO_SLICE_BYTES,
        })
    }

    pub(crate) fn verify_model<M: EncoderWspModel>(&self, model: &M) -> Result<()> {
        check_encoder_wsp_supported(model)?;
        if !self.fingerprint.matches(model) {
            return Err(Error::InvalidArgument(
                "EncoderEditSession model fingerprint mismatch (model does not match session)".into(),
            ));
        }
        Ok(())
    }

    pub fn snapshot(&mut self) {
        self.frames.push(EncoderSnapshotFrame {
            saved_cols: Vec::new(),
            saved_col_keys: HashSet::new(),
            saved_slices: BTreeMap::new(),
            saved_slice_dims: BTreeMap::new(),
            applied_len_before: self.applied.len(),
            unique_edited_added: Vec::new(),
        });
    }

    pub fn commit(&mut self) -> bool {
        let Some(top) = self.frames.pop() else { return false };
        if let Some(parent) = self.frames.last_mut() {
            for (key, col, orig) in &top.saved_cols {
                if !parent.saved_slices.contains_key(key) && parent.saved_col_keys.insert((*key, *col)) {
                    parent.saved_cols.push((*key, *col, orig.clone()));
                }
            }
            for (key, mut slice) in top.saved_slices {
                if !parent.saved_slices.contains_key(&key)
                    && let Some(&(rows, in_f)) = top.saved_slice_dims.get(&key)
                {
                    patch_saved_cols_into_slice(&mut slice, &parent.saved_cols, key, rows, in_f);
                    parent.saved_slice_dims.insert(key, (rows, in_f));
                    parent.saved_slices.insert(key, slice);
                }
            }
            parent.unique_edited_added.extend(top.unique_edited_added);
        }
        true
    }

    pub fn undo_slice_bytes(&self) -> usize {
        self.frames.iter().flat_map(|f| f.saved_slices.values()).map(RawSliceBits::byte_len).sum()
    }

    fn record_unique(&mut self, key: TargetKey, col: usize, elems: u64) {
        if let std::collections::btree_map::Entry::Vacant(e) = self.unique_edited.entry((key, col)) {
            e.insert(elems);
            if let Some(frame) = self.frames.last_mut() {
                frame.unique_edited_added.push((key, col, elems));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn save_and_write_cols(
        &mut self,
        w: &Array,
        storage: &crate::alloc::Storage,
        key: TargetKey,
        rows: usize,
        in_features: usize,
        orig_cols: Vec<(usize, RawColumnBits)>,
        new_cols: Vec<(usize, RawColumnBits)>,
    ) -> Result<()> {
        let write_res = write_columns_inplace_checked(w, storage, 0, rows, in_features, &new_cols);
        if (write_res.is_ok() || matches!(&write_res, Err((_, true))))
            && let Some(frame) = self.frames.last_mut()
            && !frame.saved_slices.contains_key(&key)
        {
            for (col, orig) in orig_cols {
                if frame.saved_col_keys.insert((key, col)) {
                    frame.saved_cols.push((key, col, orig));
                }
            }
        }
        if let Err((e, _)) = write_res {
            return Err(e);
        }
        for &(col, _) in &new_cols {
            self.record_unique(key, col, rows as u64);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_col_transform<M: EncoderWspModel>(
        &mut self,
        model: &M,
        w: &Array,
        key: TargetKey,
        rows: usize,
        in_features: usize,
        cols: &[usize],
        op_kind: &'static str,
        scalar: f32,
        mut transform: impl FnMut(usize, crate::Dtype, &RawColumnBits) -> RawColumnBits,
    ) -> Result<()> {
        let storage = check_encoder_exclusivity(model, w)?;
        let dt = w.dtype();
        let mut orig_cols = Vec::with_capacity(cols.len());
        let mut new_cols = Vec::with_capacity(cols.len());
        for (idx, &col) in cols.iter().enumerate() {
            let orig = read_column_raw(w, &storage, 0, rows, in_features, col)?;
            let updated = transform(idx, dt, &orig);
            orig_cols.push((col, orig));
            new_cols.push((col, updated));
        }
        self.save_and_write_cols(w, &storage, key, rows, in_features, orig_cols, new_cols)?;
        self.applied.push(AppliedEdit { op_kind, target: key, cols: cols.to_vec(), scalar });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_add_low_rank<M: EncoderWspModel>(
        &mut self,
        model: &M,
        layer: usize,
        target: ColumnTarget,
        cols: Option<&[u32]>,
        rank: usize,
        u_f64: &[f64],
        v_f64: &[f64],
    ) -> Result<()> {
        let (w, rows, in_f, key, _) = resolve_encoder_target(model, layer, target)?;
        let _ = validate_low_rank_factors(rows, in_f, cols, rank, u_f64, v_f64)?;
        let storage = check_encoder_exclusivity(model, w)?;
        let dt = w.dtype();
        if let Some(col_list) = cols {
            let cols_usize: Vec<usize> = col_list.iter().map(|&c| c as usize).collect();
            let mut orig_cols = Vec::with_capacity(cols_usize.len());
            let mut new_cols = Vec::with_capacity(cols_usize.len());
            for (p, &col) in cols_usize.iter().enumerate() {
                let orig = read_column_raw(w, &storage, 0, rows, in_f, col)?;
                let updated = compute_low_rank_col(dt, &orig, u_f64, &v_f64[p * rank..(p + 1) * rank], rank)?;
                orig_cols.push((col, orig));
                new_cols.push((col, updated));
            }
            self.save_and_write_cols(w, &storage, key, rows, in_f, orig_cols, new_cols)?;
            self.applied.push(AppliedEdit { op_kind: "add_low_rank", target: key, cols: cols_usize, scalar: rank as f32 });
            return Ok(());
        }
        if self.frames.last().is_some_and(|f| !f.saved_slices.contains_key(&key)) {
            let add_bytes = rows.checked_mul(in_f).and_then(|n| n.checked_mul(dt.size()))
                .ok_or_else(|| Error::Unsupported("wsp: uncommitted RawSliceBits undo buffer would exceed 8 GiB residency cap".into()))?;
            if self.undo_slice_bytes().saturating_add(add_bytes) > self.undo_slice_cap_bytes {
                return Err(Error::Unsupported("wsp: uncommitted RawSliceBits undo buffer would exceed 8 GiB residency cap".into()));
            }
        }
        let orig_slice = read_slice_raw(w, &storage, 0, rows, in_f)?;
        let new_slice = compute_low_rank_slice(dt, &orig_slice, rows, in_f, u_f64, v_f64, rank)?;
        let inserted = if let Some(frame) = self.frames.last_mut() && !frame.saved_slices.contains_key(&key) {
            let mut backup = orig_slice.clone();
            patch_saved_cols_into_slice(&mut backup, &frame.saved_cols, key, rows, in_f);
            frame.saved_slice_dims.insert(key, (rows, in_f));
            frame.saved_slices.insert(key, backup);
            true
        } else {
            false
        };
        if let Err((err, restored)) = write_slice_inplace_checked(w, &storage, 0, rows, in_f, &new_slice, Some(&orig_slice)) {
            if restored && inserted && let Some(frame) = self.frames.last_mut() {
                frame.saved_slices.remove(&key);
                frame.saved_slice_dims.remove(&key);
            }
            return Err(err);
        }
        for col in 0..in_f { self.record_unique(key, col, rows as u64); }
        self.applied.push(AppliedEdit { op_kind: "add_low_rank", target: key, cols: Vec::new(), scalar: rank as f32 });
        Ok(())
    }

    pub fn apply<M: EncoderWspModel>(&mut self, model: &mut M, op: &EditOp) -> Result<()> {
        self.verify_model(model)?;
        let is_gemma = model.wsp_arch() == EncoderWspArch::Gemma;
        match op {
            EditOp::ProjectColumns { layer, target, cols, dir_f32, alpha, norm_preserving } => {
                if !alpha.is_finite() {
                    return Err(Error::InvalidArgument(format!("alpha must be finite, got {alpha}")));
                }
                let (w, rows, in_f, key, _) = resolve_encoder_target(model, *layer, *target)?;
                validate_cols(cols, in_f)?;
                let d_res: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                let u_hat: Vec<f32> = encoder_effective_dir_f64(model, *layer, *target, &d_res)?
                    .into_iter().map(|x| x as f32).collect();
                let floor = self.collinearity_floor as f32;
                self.apply_col_transform(
                    model, w, key, rows, in_f, cols, "project_columns", *alpha,
                    |_, dt, orig| compute_projected_col(dt, orig, &u_hat, *alpha, *norm_preserving, floor),
                )?;
            }
            EditOp::ScaleColumns { layer, target, cols, scale } => {
                if !scale.is_finite() {
                    return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
                }
                let (w, rows, in_f, key, _) = resolve_encoder_target(model, *layer, *target)?;
                validate_cols(cols, in_f)?;
                if is_gemma && cols.len() == in_f && *scale > 0.0 && *scale != 1.0 {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all columns on post-normed Gemma encoder matrix cancels in RMSNorm".into(),
                    ));
                }
                self.apply_col_transform(
                    model, w, key, rows, in_f, cols, "scale_columns", *scale,
                    |_, dt, orig| compute_scaled_col(dt, orig, *scale),
                )?;
            }
            EditOp::ScaleAttentionHead { layer, head, scale } => {
                if !scale.is_finite() {
                    return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
                }
                let num_heads = model.wsp_num_heads();
                if *head >= num_heads {
                    return Err(Error::InvalidArgument(format!("head {head} out of range for num_heads = {num_heads}")));
                }
                let hd = model.wsp_head_dim();
                let cols: Vec<usize> = (*head * hd..(*head + 1) * hd).collect();
                let (w, rows, in_f, key, _) = resolve_encoder_target(model, *layer, ColumnTarget::AttnOut)?;
                validate_cols(&cols, in_f)?;
                if is_gemma && cols.len() == in_f && *scale > 0.0 && *scale != 1.0 {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all attention heads on post-normed Gemma encoder matrix cancels in RMSNorm".into(),
                    ));
                }
                self.apply_col_transform(
                    model, w, key, rows, in_f, &cols, "scale_attention_head", *scale,
                    |_, dt, orig| compute_scaled_col(dt, orig, *scale),
                )?;
            }
            EditOp::AddRank1 { layer, target, cols, u_f32, v_f32, alpha } => {
                if !alpha.is_finite() {
                    return Err(Error::InvalidArgument(format!("alpha must be finite, got {alpha}")));
                }
                if v_f32.len() != cols.len() {
                    return Err(Error::InvalidArgument(format!("AddRank1 v_f32 len {} != cols len {}", v_f32.len(), cols.len())));
                }
                if u_f32.iter().any(|x| !x.is_finite()) || v_f32.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidArgument("AddRank1 u_f32 and v_f32 must be finite".into()));
                }
                let (w, rows, in_f, key, _) = resolve_encoder_target(model, *layer, *target)?;
                if u_f32.len() != rows {
                    return Err(Error::InvalidArgument(format!("AddRank1 u_f32 len {} != rows {rows}", u_f32.len())));
                }
                validate_cols(cols, in_f)?;
                self.apply_col_transform(
                    model, w, key, rows, in_f, cols, "add_rank1", *alpha,
                    |idx, dt, orig| compute_rank1_col(dt, orig, u_f32, v_f32[idx], *alpha),
                )?;
            }
            EditOp::AddLowRank { layer, target, cols, rank, u_f64, v_f64 } => {
                self.apply_add_low_rank(model, *layer, *target, cols.as_deref(), *rank, u_f64, v_f64)?;
            }
            other => {
                return Err(Error::Unsupported(format!("wsp-encoder: EditOp {other:?} is not supported on encoder models")));
            }
        }
        self.applied_ops.push(op.clone());
        Ok(())
    }

    pub fn rollback<M: EncoderWspModel>(&mut self, model: &mut M) -> Result<bool> {
        self.verify_model(model)?;
        let Some(frame) = self.frames.last() else { return Ok(false) };
        let mut grouped: BTreeMap<TargetKey, Vec<(usize, RawColumnBits)>> = BTreeMap::new();
        for (key, col, orig) in frame.saved_cols.iter().rev() {
            grouped.entry(*key).or_default().push((*col, orig.clone()));
        }
        for &key in grouped.keys() {
            if frame.saved_slices.contains_key(&key) { continue; }
            let (w, _, _, _) = resolve_encoder_target_by_key(model, key)?;
            let _ = check_encoder_exclusivity(model, w)?;
        }
        for &key in frame.saved_slices.keys() {
            let (w, _, _, _) = resolve_encoder_target_by_key(model, key)?;
            let _ = check_encoder_exclusivity(model, w)?;
        }
        for (key, cols) in &grouped {
            if frame.saved_slices.contains_key(key) { continue; }
            let (w, rows, in_f, _) = resolve_encoder_target_by_key(model, *key)?;
            let storage = check_encoder_exclusivity(model, w)?;
            write_columns_inplace(w, &storage, 0, rows, in_f, cols)?;
        }
        for (&key, orig_slice) in &frame.saved_slices {
            let (w, rows, in_f, _) = resolve_encoder_target_by_key(model, key)?;
            let storage = check_encoder_exclusivity(model, w)?;
            write_slice_inplace(w, &storage, 0, rows, in_f, orig_slice)?;
        }
        let Some(frame) = self.frames.pop() else { return Ok(false) };
        self.applied.truncate(frame.applied_len_before);
        self.applied_ops.truncate(frame.applied_len_before);
        for (key, col, _) in frame.unique_edited_added {
            self.unique_edited.remove(&(key, col));
        }
        Ok(true)
    }

    pub fn applied_edits(&self) -> &[AppliedEdit] { &self.applied }
    pub fn applied_ops(&self) -> &[EditOp] { &self.applied_ops }
    pub fn edit_count(&self) -> usize { self.applied.len() }
    pub fn open_snapshots(&self) -> usize { self.frames.len() }
    pub fn unique_weights_edited(&self) -> u64 { self.unique_edited.values().copied().sum() }
    pub fn total_model_params(&self) -> u64 { self.total_model_params }
}
