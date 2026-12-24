//! Lifetime-free transactional [`WeightEditSession`] with bit-exact LIFO slice rollback and
//! prospective two-pass Modified Gram-Schmidt orthogonalization.

#[path = "session_basis.rs"]
mod session_basis;
#[path = "session_low_rank.rs"]
mod session_low_rank;

use super::mutate::{
    MAX_UNDO_SLICE_BYTES, RawColumnBits, RawSliceBits, check_exclusivity, check_wsp_supported,
    count_model_params, read_column_raw, read_scalar_f32_bits, write_columns_inplace,
    write_columns_inplace_checked, write_scalars_f32_inplace, write_scalars_f32_inplace_checked,
};
use super::ops::{
    ColumnTarget, EditOp, ExpertTarget, TargetKey, compute_projected_col, compute_rank1_col,
    compute_scaled_col, effective_dir_f64, resolve_column_target, resolve_expert_target,
    resolve_gemma4_down_exps_scale, resolve_target_slice, validate_cols,
};
use super::report;
use crate::nn::LlamaModel;
use crate::{Error, Result};
use reference::ops::mul;
use session_basis::{ModelFingerprint, build_pullback_gains};
use session_low_rank::SavedPleOverlay;
use std::collections::{BTreeMap, HashSet};

/// Default collinearity floor (`||d_perp||_2 / ||d_raw||_2 >= 0.15`) preventing near-collinear
/// float noise from being amplified into a unit edit vector.
pub const DEFAULT_COLLINEARITY_FLOOR: f64 = 0.15;

/// Tensor-level orthogonalization tier inside one decoder layer's FFN/attention block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TensorTarget {
    AttnOut,
    SharedDown,
    ExpertDown(usize),
}

/// Summary record of one applied [`EditOp`] for [`WeightEditSession::edits_json`].
#[derive(Clone, Debug, PartialEq)]
pub struct AppliedEdit {
    pub op_kind: &'static str,
    pub target: TargetKey,
    pub cols: Vec<usize>,
    pub scalar: f32,
}

struct SnapshotFrame {
    saved_cols: Vec<(TargetKey, usize, RawColumnBits)>,
    saved_col_keys: HashSet<(TargetKey, usize)>,
    /// Contiguous pre-frame slice snapshots for opt-in full-width `--dense-nullspace` `AddLowRank`.
    saved_slices: BTreeMap<TargetKey, RawSliceBits>,
    saved_slice_dims: BTreeMap<TargetKey, (usize, usize)>,
    /// Strict LIFO stack of `(layer, expert, orig_bits)` for `down_exps_scale` edits.
    saved_scalars: Vec<(usize, usize, u32)>,
    /// Strict LIFO stack of previous Copy-on-Read PLE overlay entries for `DampPleRows`.
    saved_ple_overlays: Vec<SavedPleOverlay>,
    protected_dirs_pushed: Vec<usize>,
    committed_dirs_pushed: Vec<(usize, TensorTarget)>,
    committed_keys_pushed: Vec<(TargetKey, usize)>,
    applied_len_before: usize,
    unique_edited_added: Vec<(TargetKey, usize, u64)>,
}

struct LayerPullbackGains {
    attn: Option<Vec<f64>>,
    dense_mlp: Option<Vec<f64>>,
    expert_down: Option<Vec<f64>>,
}

/// Lifetime-free transactional weight-editing session (`docs/FP_CONTRACT_WSP.md`).
///
/// Holds no borrow of [`LlamaModel`] so Rust callers and C ABI `'static` registries share one type.
pub struct WeightEditSession {
    fingerprint: ModelFingerprint,
    collinearity_floor: f64,
    frames: Vec<SnapshotFrame>,
    pub(crate) applied: Vec<AppliedEdit>,
    pub(crate) applied_ops: Vec<EditOp>,
    pub(crate) decoder_prefix: String,
    pub(crate) moe_layout: report::MoeTensorLayout,
    pub(crate) shared_expert_plural_layers: std::collections::BTreeSet<usize>,
    /// Deduplicated `(TargetKey, col_or_expert_idx) -> element_count` so repeat edits never double-count.
    pub(crate) unique_edited: BTreeMap<(TargetKey, usize), u64>,
    pub(crate) total_model_params: u64,
    protected_ffn_basis: BTreeMap<usize, Vec<Vec<f64>>>,
    committed_basis: BTreeMap<(usize, TensorTarget), Vec<Vec<f64>>>,
    /// Guard-accepted Regime-2 `K₁` key vectors folded into subsequent null-space rounds.
    committed_keys: BTreeMap<TargetKey, Vec<Vec<f64>>>,
    /// Cached immutable per-layer diagonal pullback gains `(attn, dense_mlp, expert_down)` for
    /// pullback-space `g^2`-weighted MGS on Gemma 4 (`post_norm * layer_output_scale`) and
    /// Inkling 2 (`1 + tap_last`). `None` on identity linear-residual models.
    pullback_gains: Option<Vec<LayerPullbackGains>>,
    routed_experts_only: bool,
    allow_routed_experts: bool,
    undo_slice_cap_bytes: usize,
    model_was_mutated_at_start: bool,
    initial_wsp_patch_digest: Option<[u8; 32]>,
    expected_epoch: u64,
    lineage_owned: bool,
    rollback_failed_depth: Option<usize>,
    pub(super) apply_dirty_write: bool,
}

impl WeightEditSession {
    /// Start a new transactional editing session bound to `model` with [`DEFAULT_COLLINEARITY_FLOOR`].
    pub fn new(model: &LlamaModel) -> Result<Self> {
        Self::with_collinearity_floor(model, DEFAULT_COLLINEARITY_FLOOR)
    }

    /// Start a new session with an explicit collinearity floor `tau` in `(0.0, 1.0]`.
    pub fn with_collinearity_floor(model: &LlamaModel, collinearity_floor: f64) -> Result<Self> {
        check_wsp_supported(model)?;
        if !collinearity_floor.is_finite() || collinearity_floor <= 0.0 || collinearity_floor > 1.0 {
            return Err(Error::InvalidArgument(format!(
                "collinearity_floor must be in (0, 1], got {collinearity_floor}"
            )));
        }
        let moe_layout = super::detach::infer_session_moe_layout(model);
        let shared_expert_plural_layers = super::detach::infer_shared_expert_plural_layers(model);
        let pullback_gains = build_pullback_gains(model)?;
        Ok(Self {
            fingerprint: ModelFingerprint::of(model),
            collinearity_floor,
            frames: Vec::new(),
            applied: Vec::new(),
            applied_ops: Vec::new(),
            decoder_prefix: model.decoder_prefix.clone(),
            moe_layout,
            shared_expert_plural_layers,
            unique_edited: BTreeMap::new(),
            total_model_params: count_model_params(model),
            protected_ffn_basis: BTreeMap::new(),
            committed_basis: BTreeMap::new(),
            committed_keys: BTreeMap::new(),
            pullback_gains,
            routed_experts_only: false,
            allow_routed_experts: false,
            undo_slice_cap_bytes: MAX_UNDO_SLICE_BYTES,
            model_was_mutated_at_start: model.wsp_mutated,
            initial_wsp_patch_digest: model.wsp_patch_digest,
            expected_epoch: model.wsp_edit_epoch,
            lineage_owned: true,
            rollback_failed_depth: None,
            apply_dirty_write: false,
        })
    }

    /// Push a new LIFO snapshot frame; all subsequent edits, seeded protected directions, and
    /// committed directions can be unwound bit-identically by [`WeightEditSession::rollback`].
    pub fn snapshot(&mut self) {
        self.frames.push(SnapshotFrame {
            saved_cols: Vec::new(),
            saved_col_keys: HashSet::new(),
            saved_slices: BTreeMap::new(),
            saved_slice_dims: BTreeMap::new(),
            saved_scalars: Vec::new(),
            saved_ple_overlays: Vec::new(),
            protected_dirs_pushed: Vec::new(),
            committed_dirs_pushed: Vec::new(),
            committed_keys_pushed: Vec::new(),
            applied_len_before: self.applied.len(),
            unique_edited_added: Vec::new(),
        });
    }

    /// Commit the top snapshot frame (infallible), retaining all applied edits and seeded /
    /// committed directions. If a parent frame is open beneath it, merges backup entries into the
    /// parent so rolling back the outer frame still unwinds inner-committed edits; otherwise frees
    /// all backup bytes immediately. Returns `false` if no snapshot frame is open.
    pub fn commit(&mut self) -> bool {
        let Some(top) = self.frames.pop() else {
            return false;
        };
        if let Some(parent) = self.frames.last_mut() {
            for (key, col, orig) in &top.saved_cols {
                if !parent.saved_slices.contains_key(key) && parent.saved_col_keys.insert((*key, *col)) {
                    parent.saved_cols.push((*key, *col, orig.clone()));
                }
            }
            parent.saved_scalars.extend(top.saved_scalars.iter().copied());
            parent.protected_dirs_pushed.extend(top.protected_dirs_pushed.iter().copied());
            parent.committed_dirs_pushed.extend(top.committed_dirs_pushed.iter().copied());
            parent.unique_edited_added.extend(top.unique_edited_added.iter().copied());
            Self::merge_frame_extensions(parent, top);
        }
        if self.rollback_failed_depth.is_some_and(|d| self.frames.len() < d) {
            self.rollback_failed_depth = (!self.frames.is_empty()).then_some(self.frames.len());
            self.lineage_owned &= !self.frames.is_empty();
        }
        true
    }

    fn advance_wsp_epoch(&mut self, model: &mut LlamaModel) {
        if model.wsp_edit_epoch != self.expected_epoch {
            self.lineage_owned = false;
        }
        model.wsp_edit_epoch = model.wsp_edit_epoch.wrapping_add(1);
        self.expected_epoch = model.wsp_edit_epoch;
    }

    fn record_dirty_write(&mut self, model: &mut LlamaModel) {
        self.advance_wsp_epoch(model);
        model.wsp_mutated = true;
        model.wsp_patch_digest = None;
        if self.frames.is_empty() {
            self.lineage_owned = false;
        } else {
            let d = self.frames.len();
            self.rollback_failed_depth = Some(self.rollback_failed_depth.map_or(d, |p| p.min(d)));
        }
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
    fn apply_col_transform(
        &mut self,
        model: &LlamaModel,
        w: &crate::Array,
        key: TargetKey,
        expert_base: usize,
        rows: usize,
        in_features: usize,
        cols: &[usize],
        op_kind: &'static str,
        scalar: f32,
        mut transform: impl FnMut(usize, crate::Dtype, &RawColumnBits) -> RawColumnBits,
    ) -> Result<()> {
        let storage = check_exclusivity(model, w)?;
        let dt = w.dtype();
        let mut orig_cols = Vec::with_capacity(cols.len());
        let mut new_cols = Vec::with_capacity(cols.len());
        for (idx, &col) in cols.iter().enumerate() {
            let orig = read_column_raw(w, &storage, expert_base, rows, in_features, col)?;
            let updated = transform(idx, dt, &orig);
            orig_cols.push((col, orig));
            new_cols.push((col, updated));
        }
        self.save_and_write_cols(w, &storage, key, expert_base, rows, in_features, orig_cols, new_cols)?;
        self.applied.push(AppliedEdit {
            op_kind,
            target: key,
            cols: cols.to_vec(),
            scalar,
        });
        Ok(())
    }

    /// Apply one surgical [`EditOp`] in-place on `model` after full validation and exclusivity proof.
    pub fn apply(&mut self, model: &mut LlamaModel, op: &EditOp) -> Result<()> {
        self.verify_model(model)?;
        self.check_routed_experts_allowed(op)?;
        self.apply_dirty_write = false;
        let res: Result<()> = (|| {
            match op {
            EditOp::ProjectColumns { layer, target, cols, dir_f32, alpha, norm_preserving } => {
                if model
                    .gemma4
                    .as_ref()
                    .is_some_and(|g4| g4.ple.is_some() || g4.layers.iter().any(|l| l.ple.is_some()))
                {
                    return Err(Error::Unsupported(super::ops::GEMMA4_PLE_DIRECTIONAL_ERR.into()));
                }
                if !alpha.is_finite() {
                    return Err(Error::InvalidArgument(format!("alpha must be finite, got {alpha}")));
                }
                let (w, rows, in_f, key, pb) = resolve_column_target(model, *layer, *target)?;
                validate_cols(cols, in_f)?;
                let d_res: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                let u_hat: Vec<f32> = effective_dir_f64(model, *layer, pb, &d_res)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect();
                let floor = self.collinearity_floor as f32;
                self.apply_col_transform(
                    model, w, key, 0, rows, in_f, cols, "project_columns", *alpha,
                    |_, dt, orig| compute_projected_col(dt, orig, &u_hat, *alpha, *norm_preserving, floor),
                )?;
            }
            EditOp::ScaleColumns { layer, target, cols, scale } => {
                if !scale.is_finite() {
                    return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
                }
                let (w, rows, in_f, key, _) = resolve_column_target(model, *layer, *target)?;
                validate_cols(cols, in_f)?;
                if model.gemma4.is_some() && cols.len() == in_f && *scale > 0.0 && *scale != 1.0 {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all columns on post-normed Gemma 4 matrix cancels in RMSNorm".into(),
                    ));
                }
                if let Some(ink) = &model.inkling2
                    && matches!(target, ColumnTarget::AttnOut)
                    && (*layer).is_multiple_of(ink.config.attn_res_block_size)
                    && cols.len() == in_f
                    && *scale > 0.0
                    && *scale != 1.0
                {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all columns on Inkling 2 block-boundary o_proj cancels in norm_depth_block".into(),
                    ));
                }
                self.apply_col_transform(
                    model, w, key, 0, rows, in_f, cols, "scale_columns", *scale,
                    |_, dt, orig| compute_scaled_col(dt, orig, *scale),
                )?;
            }
            EditOp::ScaleAttentionHead { layer, head, scale } => {
                if !scale.is_finite() {
                    return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
                }
                let num_heads = model.config.num_heads;
                if *head >= num_heads {
                    return Err(Error::InvalidArgument(format!(
                        "head {head} out of range for num_heads = {num_heads}"
                    )));
                }
                if let Some(ink) = &model.inkling2
                    && *layer >= ink.layers.len()
                {
                    return Err(Error::InvalidArgument(format!(
                        "layer {layer} out of range for model with {} layers",
                        ink.layers.len()
                    )));
                }
                let hd = match &model.gemma4 {
                    Some(g4) => g4
                        .layers
                        .get(*layer)
                        .ok_or_else(|| Error::InvalidArgument(format!("layer {layer} out of range")))?
                        .head_dim,
                    None => model.config.head_dim,
                };
                let cols: Vec<usize> = (*head * hd..(*head + 1) * hd).collect();
                let (w, rows, in_f, key, _) = resolve_column_target(model, *layer, ColumnTarget::AttnOut)?;
                validate_cols(&cols, in_f)?;
                if model.gemma4.is_some() && cols.len() == in_f && *scale > 0.0 && *scale != 1.0 {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all attention heads on post-normed Gemma 4 matrix cancels in RMSNorm".into(),
                    ));
                }
                if let Some(ink) = &model.inkling2
                    && (*layer).is_multiple_of(ink.config.attn_res_block_size)
                    && cols.len() == in_f
                    && *scale > 0.0
                    && *scale != 1.0
                {
                    return Err(Error::InvalidArgument(
                        "uniform scaling across all attention heads on Inkling 2 block-boundary o_proj cancels in norm_depth_block".into(),
                    ));
                }
                self.apply_col_transform(
                    model, w, key, 0, rows, in_f, &cols, "scale_attention_head", *scale,
                    |_, dt, orig| compute_scaled_col(dt, orig, *scale),
                )?;
            }
            EditOp::AddRank1 { layer, target, cols, u_f32, v_f32, alpha } => {
                if model.gemma4.is_some() {
                    return Err(Error::Unsupported(
                        "EditOp::AddRank1 is not supported on post-normed Gemma 4 models".into(),
                    ));
                }
                if model.inkling2.is_some() {
                    return Err(Error::Unsupported(
                        "EditOp::AddRank1 is not supported on post-shortconv Inkling 2 models".into(),
                    ));
                }
                if !alpha.is_finite() {
                    return Err(Error::InvalidArgument(format!("alpha must be finite, got {alpha}")));
                }
                if u_f32.iter().any(|x| !x.is_finite()) || v_f32.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidArgument("AddRank1 u_f32 and v_f32 must be finite".into()));
                }
                let (w, rows, in_f, key, _) = resolve_column_target(model, *layer, *target)?;
                validate_cols(cols, in_f)?;
                if u_f32.len() != rows {
                    return Err(Error::InvalidArgument(format!(
                        "AddRank1 u_f32 len {} != rows {rows}",
                        u_f32.len()
                    )));
                }
                if v_f32.len() != cols.len() {
                    return Err(Error::InvalidArgument(format!(
                        "AddRank1 v_f32 len {} != cols.len() {}",
                        v_f32.len(),
                        cols.len()
                    )));
                }
                self.apply_col_transform(
                    model, w, key, 0, rows, in_f, cols, "add_rank1", *alpha,
                    |idx, dt, orig| compute_rank1_col(dt, orig, u_f32, v_f32[idx], *alpha),
                )?;
            }
            EditOp::ProjectExpertColumns {
                layer, target, expert, cols, dir_f32, alpha, norm_preserving,
            } => {
                if !alpha.is_finite() {
                    return Err(Error::InvalidArgument(format!("alpha must be finite, got {alpha}")));
                }
                let (w, _, rows, in_f, key, pb) = resolve_expert_target(model, *layer, *target, *expert)?;
                validate_cols(cols, in_f)?;
                let d_res: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                let u_hat: Vec<f32> = effective_dir_f64(model, *layer, pb, &d_res)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect();
                let floor = self.collinearity_floor as f32;
                self.apply_col_transform(
                    model, w, key, *expert * rows * in_f, rows, in_f, cols,
                    "project_expert_columns", *alpha,
                    |_, dt, orig| compute_projected_col(dt, orig, &u_hat, *alpha, *norm_preserving, floor),
                )?;
            }
            EditOp::ScaleExpertColumns { layer, target, expert, cols, scale } => {
                if !scale.is_finite() {
                    return Err(Error::InvalidArgument(format!("scale must be finite, got {scale}")));
                }
                let (w, num_e, rows, in_f, key, _) = resolve_expert_target(model, *layer, *target, *expert)?;
                validate_cols(cols, in_f)?;
                if matches!(target, ExpertTarget::Gemma4MoeDown)
                    && cols.len() == in_f
                    && *scale > 0.0
                    && *scale != 1.0
                {
                    let top_k = model.gemma4.as_ref().map_or(1, |g4| g4.config.num_experts_per_tok);
                    if top_k == 1 || num_e == 1 {
                        return Err(Error::InvalidArgument(
                            "uniform scaling across all columns on post-normed Gemma 4 expert matrix cancels in RMSNorm".into(),
                        ));
                    }
                }
                self.apply_col_transform(
                    model, w, key, *expert * rows * in_f, rows, in_f, cols,
                    "scale_expert_columns", *scale,
                    |_, dt, orig| compute_scaled_col(dt, orig, *scale),
                )?;
            }
            EditOp::ScaleExpertScalar { layer, expert, scale } => {
                self.apply_expert_scalars(model, *layer, &[(*expert, *scale)], "scale_expert_scalar")?;
            }
            EditOp::ScaleExpertScalarsBatch { layer, multipliers } => {
                self.apply_expert_scalars(model, *layer, multipliers, "scale_expert_scalars_batch")?;
            }
            EditOp::AddLowRank { layer, target, cols, rank, u_f64, v_f64 } => {
                self.apply_add_low_rank(model, *layer, *target, cols.as_deref(), *rank, u_f64, v_f64)?;
            }
            EditOp::AddExpertLowRank { layer, target, expert, cols, rank, u_f64, v_f64 } => {
                self.apply_add_expert_low_rank(
                    model, *layer, *target, *expert, cols.as_deref(), *rank, u_f64, v_f64,
                )?;
            }
            EditOp::DampPleRows { table_id, rows, scale_f32_bits, ple_shard_sha256 } => {
                self.apply_damp_ple_rows(model, *table_id, rows, *scale_f32_bits, ple_shard_sha256)?;
            }
            }
            Ok(())
        })();
        if let Err(e) = res {
            if self.apply_dirty_write {
                self.apply_dirty_write = false;
                self.record_dirty_write(model);
            }
            return Err(e);
        }
        self.advance_wsp_epoch(model);
        self.applied_ops.push(op.clone());
        model.wsp_mutated = true;
        model.wsp_patch_digest =
            if self.model_was_mutated_at_start || !self.lineage_owned || self.rollback_failed_depth.is_some() {
                None
            } else {
                Some(report::canonical_patch_digest(&self.applied_ops, self.collinearity_floor))
            };
        Ok(())
    }

    fn apply_expert_scalars(
        &mut self,
        model: &mut LlamaModel,
        layer: usize,
        multipliers: &[(usize, f32)],
        op_kind: &'static str,
    ) -> Result<()> {
        if multipliers.is_empty() {
            return Err(Error::InvalidArgument("multipliers must be non-empty".into()));
        }
        let (scale_arr, num_e, src_dt) = resolve_gemma4_down_exps_scale(model, layer)?;
        for &(e, m) in multipliers {
            if e >= num_e {
                return Err(Error::InvalidArgument(format!(
                    "expert {e} out of range for layer {layer} ({num_e} experts)"
                )));
            }
            if !m.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "expert scale multiplier must be finite, got {m}"
                )));
            }
        }
        // Uniform scaling guard: post_ffw_norm_2 cancels positive uniform scaling (and any
        // single-expert positive scaling when `top_k == 1`).
        let mut per_expert: BTreeMap<usize, f32> = BTreeMap::new();
        for &(e, m) in multipliers {
            let entry = per_expert.entry(e).or_insert(1.0_f32);
            *entry = mul(*entry, m);
        }
        let top_k = model.gemma4.as_ref().map_or(1, |g4| g4.config.num_experts_per_tok);
        if top_k == 1 && per_expert.values().any(|&m| m > 0.0 && (m - 1.0_f32).abs() > 1e-7) {
            return Err(Error::InvalidArgument(
                "uniform scaling across all E experts cancels in Gemma 4 post_ffw_norm_2".into(),
            ));
        }
        if per_expert.len() == num_e {
            let mut vals = per_expert.values().copied();
            if let Some(first) = vals.next()
                && first > 0.0
                && (first - 1.0_f32).abs() > 1e-7
                && vals.all(|v| (v - first).abs() <= 1e-6)
            {
                return Err(Error::InvalidArgument(
                    "uniform scaling across all E experts cancels in Gemma 4 post_ffw_norm_2".into(),
                ));
            }
        }

        let storage = check_exclusivity(model, scale_arr)?;
        let mut cur_bits: BTreeMap<usize, u32> = BTreeMap::new();
        let mut saved_seq = Vec::with_capacity(multipliers.len());
        let mut final_writes: BTreeMap<usize, u32> = BTreeMap::new();
        for &(e, m) in multipliers {
            let prev_bits = match cur_bits.get(&e) {
                Some(&b) => b,
                None => read_scalar_f32_bits(scale_arr, &storage, e)?,
            };
            saved_seq.push((layer, e, prev_bits));
            let next_bits = if m == 1.0 {
                prev_bits
            } else {
                let prod = mul(f32::from_bits(prev_bits), m);
                let rounded = match src_dt {
                    crate::Dtype::BF16 => reference::fp::bf16_to_f32(reference::fp::f32_to_bf16(prod)),
                    crate::Dtype::F16 => reference::fp::f16_to_f32(reference::fp::f32_to_f16(prod)),
                    _ => prod,
                };
                rounded.to_bits()
            };
            cur_bits.insert(e, next_bits);
            final_writes.insert(e, next_bits);
        }
        let writes: Vec<(usize, u32)> = final_writes.into_iter().collect();
        let write_res = write_scalars_f32_inplace_checked(scale_arr, &storage, &writes);
        if (write_res.is_ok() || matches!(&write_res, Err((_, true))))
            && let Some(frame) = self.frames.last_mut()
        {
            frame.saved_scalars.extend(saved_seq);
        }
        if let Err((e, submitted)) = write_res {
            self.apply_dirty_write = submitted;
            return Err(e);
        }
        let key = TargetKey::Gemma4DownExpsScale(layer);
        let mut cols = Vec::with_capacity(writes.len());
        for &(e, _) in &writes {
            self.record_unique(key, e, 1);
            cols.push(e);
        }
        self.applied.push(AppliedEdit {
            op_kind,
            target: key,
            cols,
            scalar: multipliers[0].1,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn save_and_write_cols(
        &mut self,
        w: &crate::Array,
        storage: &crate::alloc::Storage,
        key: TargetKey,
        expert_base: usize,
        rows: usize,
        in_features: usize,
        orig_cols: Vec<(usize, RawColumnBits)>,
        new_cols: Vec<(usize, RawColumnBits)>,
    ) -> Result<()> {
        let write_res = write_columns_inplace_checked(w, storage, expert_base, rows, in_features, &new_cols);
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
        if let Err((e, submitted)) = write_res {
            self.apply_dirty_write = submitted;
            return Err(e);
        }
        for &(col, _) in &new_cols {
            self.record_unique(key, col, rows as u64);
        }
        Ok(())
    }

    /// Pop the top snapshot frame and unwind all saved raw bits and committed basis vectors in
    /// strict reverse (LIFO) order with zero arithmetic / zero `R_dt`.
    ///
    /// Pre-validates target resolution and whole-model storage exclusivity on every distinct
    /// [`TargetKey`] and scalar layer *before* writing any bytes or popping `self.frames`.
    pub fn rollback(&mut self, model: &mut LlamaModel) -> Result<bool> {
        self.verify_model(model)?;
        let Some(frame) = self.frames.last() else {
            return Ok(false);
        };

        let mut grouped: BTreeMap<TargetKey, Vec<(usize, RawColumnBits)>> = BTreeMap::new();
        for (key, col, orig) in frame.saved_cols.iter().rev() {
            grouped.entry(*key).or_default().push((*col, orig.clone()));
        }
        let mut scalar_restore: BTreeMap<usize, BTreeMap<usize, u32>> = BTreeMap::new();
        for &(layer, expert, orig_bits) in frame.saved_scalars.iter().rev() {
            scalar_restore.entry(layer).or_default().insert(expert, orig_bits);
        }

        // Pre-validate every distinct column target, slice, PLE table, and scalar layer before mutating.
        for &key in grouped.keys() {
            if frame.saved_slices.contains_key(&key) || matches!(key, TargetKey::PleTable(_)) {
                continue;
            }
            let (w, _, _, _) = resolve_target_slice(model, key)?;
            let _ = check_exclusivity(model, w)?;
        }
        self.prevalidate_rollback_slices(model, frame)?;
        for &layer in scalar_restore.keys() {
            let (scale_arr, _, _) = resolve_gemma4_down_exps_scale(model, layer)?;
            let _ = check_exclusivity(model, scale_arr)?;
        }

        // 1-3. Unwind columns, slices/PLE overlays, and down_exps_scale in strict LIFO order.
        let unwind_res: Result<()> = (|| {
            for (key, cols) in &grouped {
                if matches!(key, TargetKey::Gemma4DownExpsScale(_) | TargetKey::PleTable(_))
                    || frame.saved_slices.contains_key(key)
                {
                    continue;
                }
                let (w, expert_base, rows, in_f) = resolve_target_slice(model, *key)?;
                let storage = check_exclusivity(model, w)?;
                write_columns_inplace(w, &storage, expert_base, rows, in_f, cols)?;
            }
            self.restore_rollback_slices(model, frame)?;
            for (layer, per_e) in scalar_restore {
                let (scale_arr, _, _) = resolve_gemma4_down_exps_scale(model, layer)?;
                let storage = check_exclusivity(model, scale_arr)?;
                let entries: Vec<(usize, u32)> = per_e.into_iter().collect();
                write_scalars_f32_inplace(scale_arr, &storage, &entries)?;
            }
            Ok(())
        })();
        if let Err(e) = unwind_res {
            self.record_dirty_write(model);
            return Err(e);
        }

        // 4. All restores succeeded: pop frame and unwind protected/committed directions, keys & logs.
        let Some(frame) = self.frames.pop() else { return Ok(false); };
        let did_weight_or_op_unwind = !frame.saved_cols.is_empty()
            || !frame.saved_slices.is_empty()
            || !frame.saved_scalars.is_empty()
            || !frame.saved_ple_overlays.is_empty()
            || frame.applied_len_before < self.applied_ops.len();
        for layer in frame.protected_dirs_pushed.into_iter().rev() {
            if let Some(v) = self.protected_ffn_basis.get_mut(&layer) { v.pop(); }
        }
        for (layer, target) in frame.committed_dirs_pushed.into_iter().rev() {
            if let Some(v) = self.committed_basis.get_mut(&(layer, target)) { v.pop(); }
        }
        self.unwind_committed_keys(frame.committed_keys_pushed);
        self.applied.truncate(frame.applied_len_before);
        self.applied_ops.truncate(frame.applied_len_before);
        for (key, col, _) in frame.unique_edited_added {
            self.unique_edited.remove(&(key, col));
        }
        if did_weight_or_op_unwind {
            self.advance_wsp_epoch(model);
            if self.lineage_owned && self.rollback_failed_depth.is_some_and(|d| self.frames.len() < d) {
                self.rollback_failed_depth = None;
            }
            if !self.lineage_owned || self.rollback_failed_depth.is_some() {
                model.wsp_mutated = true;
                model.wsp_patch_digest = None;
            } else if self.applied_ops.is_empty() {
                model.wsp_mutated = self.model_was_mutated_at_start;
                model.wsp_patch_digest = self.initial_wsp_patch_digest;
            } else if self.model_was_mutated_at_start {
                model.wsp_mutated = true;
                model.wsp_patch_digest = None;
            } else {
                model.wsp_patch_digest = Some(report::canonical_patch_digest(&self.applied_ops, self.collinearity_floor));
            }
        }
        Ok(true)
    }

    pub fn applied_edits(&self) -> &[AppliedEdit] { &self.applied }
    pub fn edit_count(&self) -> usize { self.applied.len() }
    pub fn open_snapshots(&self) -> usize { self.frames.len() }
    pub fn unique_weights_edited(&self) -> u64 { self.unique_edited.values().copied().sum() }
    pub fn total_model_params(&self) -> u64 { self.total_model_params }
    pub fn weights_edited_pct(&self) -> f64 {
        if self.total_model_params == 0 { 0.0 } else { (self.unique_weights_edited() as f64) * 100.0 / (self.total_model_params as f64) }
    }
    pub(crate) fn is_inkling2(&self) -> bool { self.fingerprint.is_inkling2 }
    pub(crate) fn has_committed_basis(&self, layer: usize, target: TensorTarget) -> bool {
        self.committed_basis.get(&(layer, target)).is_some_and(|v| !v.is_empty())
    }
    /// Deterministic JSON report of applied edits, per-layer counts, deduplicated
    /// `unique_weights_edited`, `total_model_params`, `weights_edited_pct`, and canonical GGUF
    /// tensor names + column indices for downstream `verify-quant`.
    pub fn edits_json(&self) -> String { report::edits_json(self) }
    /// Canonical SHA-256 digest of the session's ordered `applied_ops` and effective `collinearity_floor`.
    pub fn ops_digest(&self) -> [u8; 32] { report::canonical_patch_digest(&self.applied_ops, self.collinearity_floor) }
    pub(crate) fn collinearity_floor(&self) -> f64 { self.collinearity_floor }
    pub(crate) fn protected_ffn_basis_map(&self) -> &BTreeMap<usize, Vec<Vec<f64>>> { &self.protected_ffn_basis }
    pub(crate) fn committed_basis_map(&self) -> &BTreeMap<(usize, TensorTarget), Vec<Vec<f64>>> { &self.committed_basis }

    pub(crate) fn install_restored_bases(
        &mut self,
        protected: BTreeMap<usize, Vec<Vec<f64>>>,
        committed: BTreeMap<(usize, TensorTarget), Vec<Vec<f64>>>,
    ) {
        self.protected_ffn_basis = protected;
        self.committed_basis = committed;
    }
}
