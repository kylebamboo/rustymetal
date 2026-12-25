//! Low-rank (`AddLowRank` / `AddExpertLowRank`), Copy-on-Read PLE damping (`DampPleRows`),
//! `RawSliceBits` 8 GiB undo cap, `committed_keys` LIFO tracking, and `--targets routed-experts`
//! enforcement for [`super::WeightEditSession`].

use super::super::low_rank::{
    MAX_COMMITTED_KEYS_PER_TARGET, compute_low_rank_col, compute_low_rank_slice, resolve_ple_table,
    validate_low_rank_factors,
};
use super::super::mutate::{
    RawColumnBits, RawSliceBits, check_exclusivity, read_column_raw, read_slice_raw,
    write_slice_inplace, write_slice_inplace_checked,
};
use super::super::ops::{
    ColumnTarget, EditOp, ExpertTarget, TargetKey, norm_f64, resolve_column_target,
    resolve_expert_target, resolve_target_slice,
};
use super::{AppliedEdit, SnapshotFrame, WeightEditSession};
use crate::nn::LlamaModel;
use crate::ple_store::RowKey;
use crate::{Error, Result};
use std::collections::BTreeMap;

/// Patch any already-saved per-column pre-frame backups for `key` into a newly captured
/// `RawSliceBits` so the slice snapshot holds the exact pre-frame bits of every column.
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

impl WeightEditSession {
    /// Enable or disable fail-closed `--targets routed-experts` mode (forbids `AttnOut`,
    /// `DenseMlp`, `SharedExpert`, `ScaleAttentionHead`; permits only `MoeDown` / `Gemma4MoeDown`
    /// and `DampPleRows`, and implies `allow_routed_experts = true` while enabled).
    pub fn set_routed_experts_only(&mut self, enabled: bool) {
        self.routed_experts_only = enabled;
    }

    pub fn routed_experts_only(&self) -> bool {
        self.routed_experts_only
    }

    /// Explicitly opt in or out of editing routed MoE expert weights (`MoeDown` / `Gemma4MoeDown`).
    /// Disabled by default (`false`) under the safe-target policy; `set_routed_experts_only(true)`
    /// implies `allow_routed_experts() == true`.
    pub fn set_allow_routed_experts(&mut self, enabled: bool) {
        self.allow_routed_experts = enabled;
    }

    pub fn allow_routed_experts(&self) -> bool {
        self.allow_routed_experts || self.routed_experts_only
    }

    /// MoE tensor layout inferred from `w0_identity` / checkpoint headers at session creation.
    pub fn moe_layout(&self) -> super::super::report::MoeTensorLayout {
        self.moe_layout
    }

    /// Current total uncommitted `RawSliceBits` undo bytes across all open snapshot frames.
    pub fn undo_slice_bytes(&self) -> usize {
        self.frames
            .iter()
            .flat_map(|f| f.saved_slices.values())
            .map(RawSliceBits::byte_len)
            .sum()
    }

    /// Override the uncommitted `RawSliceBits` undo cap (default `8 GiB`) for unit testing.
    #[doc(hidden)]
    pub fn set_undo_slice_cap_for_test(&mut self, cap_bytes: usize) {
        self.undo_slice_cap_bytes = cap_bytes;
    }

    /// Read-only view of committed Regime-2 `K₁` key vectors for `key` (`&[]` if none).
    pub fn committed_keys(&self, key: TargetKey) -> &[Vec<f64>] {
        self.committed_keys.get(&key).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn committed_keys_map(&self) -> &BTreeMap<TargetKey, Vec<Vec<f64>>> {
        &self.committed_keys
    }

    pub(crate) fn install_restored_committed_keys(
        &mut self,
        keys: BTreeMap<TargetKey, Vec<Vec<f64>>>,
    ) {
        self.committed_keys = keys;
    }

    /// Append guard-accepted Regime-2 `K₁` vectors for `key` (unwound in strict LIFO order if
    /// the open snapshot frame rolls back).
    pub fn push_committed_keys(&mut self, key: TargetKey, keys: Vec<Vec<f64>>) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let existing = self.committed_keys.get(&key).map_or(0, Vec::len);
        if existing.saturating_add(keys.len()) > MAX_COMMITTED_KEYS_PER_TARGET {
            return Err(Error::InvalidArgument(format!(
                "committed_keys for {key:?} would exceed maximum {MAX_COMMITTED_KEYS_PER_TARGET}"
            )));
        }
        for k in &keys {
            let n = norm_f64(k);
            if k.is_empty() || !n.is_finite() || n <= 0.0 {
                return Err(Error::InvalidArgument(
                    "committed_keys vector must be non-empty, finite, and have norm > 0".into(),
                ));
            }
        }
        let count = keys.len();
        self.committed_keys.entry(key).or_default().extend(keys);
        if let Some(frame) = self.frames.last_mut() {
            frame.committed_keys_pushed.push((key, count));
        }
        Ok(())
    }

    pub(super) fn check_routed_experts_allowed(&self, op: &EditOp) -> Result<()> {
        super::super::ops::check_safe_edit_op(op, self.allow_routed_experts())?;
        if !self.routed_experts_only {
            return Ok(());
        }
        Self::check_routed_only_op(op)
    }

    pub(crate) fn check_routed_only_op(op: &EditOp) -> Result<()> {
        let forbidden: Option<&str> = match op {
            EditOp::ProjectColumns { target, .. }
            | EditOp::ScaleColumns { target, .. }
            | EditOp::AddRank1 { target, .. }
            | EditOp::AddLowRank { target, .. } => Some(match target {
                ColumnTarget::AttnOut => "AttnOut",
                ColumnTarget::LinearAttnOut => "LinearAttnOut",
                ColumnTarget::DenseMlp => "DenseMlp",
                ColumnTarget::SharedExpert => "SharedExpert",
            }),
            EditOp::ScaleAttentionHead { .. } => Some("ScaleAttentionHead"),
            EditOp::ScaleExpertScalar { .. } | EditOp::ScaleExpertScalarsBatch { .. } => {
                Some("Gemma4DownExpsScale")
            }
            EditOp::ProjectExpertColumns { .. }
            | EditOp::ScaleExpertColumns { .. }
            | EditOp::AddExpertLowRank { .. }
            => None,
            EditOp::DampPleRows { scale_f32_bits, .. } if f32::from_bits(*scale_f32_bits) < 1.0 => None,
            EditOp::DampPleRows { .. } => Some("DampPleRows"),
        };
        if let Some(kind) = forbidden {
            return Err(Error::InvalidArgument(format!(
                "wsp: --targets routed-experts forbids frozen trunk target {kind}"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_low_rank_target(
        &mut self,
        model: &LlamaModel,
        w: &crate::Array,
        key: TargetKey,
        expert_base: usize,
        rows: usize,
        in_features: usize,
        cols: Option<&[u32]>,
        rank: usize,
        u_f64: &[f64],
        v_f64: &[f64],
        op_kind: &'static str,
    ) -> Result<()> {
        let _cols_len = validate_low_rank_factors(rows, in_features, cols, rank, u_f64, v_f64)?;
        let storage = check_exclusivity(model, w)?;
        let dt = w.dtype();

        if let Some(col_list) = cols {
            // Column-sparse default fast path: read/snapshot/write ONLY columns in C (`saved_cols`).
            let cols_usize: Vec<usize> = col_list.iter().map(|&c| c as usize).collect();
            let mut orig_cols = Vec::with_capacity(cols_usize.len());
            let mut new_cols = Vec::with_capacity(cols_usize.len());
            for (p, &col) in cols_usize.iter().enumerate() {
                let orig = read_column_raw(w, &storage, expert_base, rows, in_features, col)?;
                let v_row = &v_f64[p * rank..(p + 1) * rank];
                let updated = compute_low_rank_col(dt, &orig, u_f64, v_row, rank)?;
                orig_cols.push((col, orig));
                new_cols.push((col, updated));
            }
            self.save_and_write_cols(
                w,
                &storage,
                key,
                expert_base,
                rows,
                in_features,
                orig_cols,
                new_cols,
            )?;
            self.applied.push(AppliedEdit {
                op_kind,
                target: key,
                cols: cols_usize,
                scalar: rank as f32,
            });
            return Ok(());
        }

        // Full-width opt-in path (`--dense-nullspace`, `cols: None`): contiguous `RawSliceBits` +
        // 8 GiB undo cap + chunked 1-D `write_slice_inplace`.
        let need_new_slice_backup = self
            .frames
            .last()
            .is_some_and(|f| !f.saved_slices.contains_key(&key));
        if need_new_slice_backup {
            let add_bytes = rows
                .checked_mul(in_features)
                .and_then(|n| n.checked_mul(dt.size()))
                .ok_or_else(|| Error::Unsupported("wsp: uncommitted RawSliceBits undo buffer would exceed 8 GiB residency cap".into()))?;
            let total_after = self.undo_slice_bytes().saturating_add(add_bytes);
            if total_after > self.undo_slice_cap_bytes {
                return Err(Error::Unsupported(
                    "wsp: uncommitted RawSliceBits undo buffer would exceed 8 GiB residency cap"
                        .into(),
                ));
            }
        }

        let orig_slice = read_slice_raw(w, &storage, expert_base, rows, in_features)?;
        let new_slice = compute_low_rank_slice(dt, &orig_slice, rows, in_features, u_f64, v_f64, rank)?;

        // Stage the undo entry BEFORE mutating the first chunk so partial mid-chunk errors
        // always have a valid pre-frame backup if immediate restoration fails.
        let inserted_undo = if let Some(frame) = self.frames.last_mut()
            && !frame.saved_slices.contains_key(&key)
        {
            let mut backup = orig_slice.clone();
            patch_saved_cols_into_slice(&mut backup, &frame.saved_cols, key, rows, in_features);
            frame.saved_slice_dims.insert(key, (rows, in_features));
            frame.saved_slices.insert(key, backup);
            true
        } else {
            false
        };

        if let Err((err, restored_cleanly)) = write_slice_inplace_checked(
            w,
            &storage,
            expert_base,
            rows,
            in_features,
            &new_slice,
            Some(&orig_slice),
        ) {
            if restored_cleanly {
                if inserted_undo
                    && let Some(frame) = self.frames.last_mut()
                {
                    frame.saved_slices.remove(&key);
                    frame.saved_slice_dims.remove(&key);
                }
            } else {
                self.apply_dirty_write = true;
            }
            return Err(err);
        }
        for col in 0..in_features {
            self.record_unique(key, col, rows as u64);
        }
        self.applied.push(AppliedEdit {
            op_kind,
            target: key,
            cols: Vec::new(),
            scalar: rank as f32,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_add_low_rank(
        &mut self,
        model: &LlamaModel,
        layer: usize,
        target: ColumnTarget,
        cols: Option<&[u32]>,
        rank: usize,
        u_f64: &[f64],
        v_f64: &[f64],
    ) -> Result<()> {
        let (w, rows, in_f, key, _) = resolve_column_target(model, layer, target)?;
        self.apply_low_rank_target(
            model,
            w,
            key,
            0,
            rows,
            in_f,
            cols,
            rank,
            u_f64,
            v_f64,
            "add_low_rank",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_add_expert_low_rank(
        &mut self,
        model: &LlamaModel,
        layer: usize,
        target: ExpertTarget,
        expert: usize,
        cols: Option<&[u32]>,
        rank: usize,
        u_f64: &[f64],
        v_f64: &[f64],
    ) -> Result<()> {
        let (w, _, rows, in_f, key, _) = resolve_expert_target(model, layer, target, expert)?;
        self.apply_low_rank_target(
            model,
            w,
            key,
            expert * rows * in_f,
            rows,
            in_f,
            cols,
            rank,
            u_f64,
            v_f64,
            "add_expert_low_rank",
        )
    }

    pub(super) fn apply_damp_ple_rows(
        &mut self,
        model: &LlamaModel,
        table_id: u16,
        rows: &[u64],
        scale_f32_bits: u32,
        ple_shard_sha256: &str,
    ) -> Result<()> {
        let tbl = resolve_ple_table(model, table_id)?;
        if !ple_shard_sha256.is_empty() {
            match tbl.shard_header_sha256() {
                Some(loaded_sha) if loaded_sha == ple_shard_sha256 => {}
                Some(loaded_sha) => {
                    return Err(Error::InvalidArgument(format!(
                        "WSP PLE shard identity mismatch (expected {ple_shard_sha256}, got {loaded_sha})"
                    )));
                }
                None => {
                    return Err(Error::InvalidArgument(format!(
                        "WSP PLE shard identity mismatch (expected {ple_shard_sha256}, got none)"
                    )));
                }
            }
        }
        let scale = f32::from_bits(scale_f32_bits);
        let undo = tbl.apply_row_damping(table_id, rows, scale)?;
        if let Some(frame) = self.frames.last_mut() {
            frame.saved_ple_overlays.push((table_id, undo));
        }
        let key = TargetKey::PleTable(table_id);
        let row_cols = tbl.cols() as u64;
        for &r in rows {
            if let Ok(r_us) = usize::try_from(r) {
                self.record_unique(key, r_us, row_cols);
            }
        }
        self.applied.push(AppliedEdit {
            op_kind: "damp_ple_rows",
            target: key,
            cols: rows.iter().filter_map(|&r| usize::try_from(r).ok()).collect(),
            scalar: scale,
        });
        Ok(())
    }

    pub(super) fn merge_frame_extensions(parent: &mut SnapshotFrame, top: SnapshotFrame) {
        for (key, mut slice) in top.saved_slices {
            if !parent.saved_slices.contains_key(&key) {
                if let Some((rows, in_f)) = top.saved_slice_dims.get(&key).copied() {
                    patch_saved_cols_into_slice(&mut slice, &parent.saved_cols, key, rows, in_f);
                    parent.saved_slice_dims.insert(key, (rows, in_f));
                }
                parent.saved_slices.insert(key, slice);
            }
        }
        parent.saved_ple_overlays.extend(top.saved_ple_overlays);
        parent.committed_keys_pushed.extend(top.committed_keys_pushed);
    }

    pub(super) fn prevalidate_rollback_slices(&self, model: &LlamaModel, frame: &SnapshotFrame) -> Result<()> {
        for &key in frame.saved_slices.keys() {
            let (w, _, _, _) = resolve_target_slice(model, key)?;
            let _ = check_exclusivity(model, w)?;
        }
        for &(table_id, _) in &frame.saved_ple_overlays {
            let _ = resolve_ple_table(model, table_id)?;
        }
        Ok(())
    }

    pub(super) fn restore_rollback_slices(&self, model: &LlamaModel, frame: &SnapshotFrame) -> Result<()> {
        for (&key, slice) in &frame.saved_slices {
            let (w, expert_base, rows, in_f) = resolve_target_slice(model, key)?;
            let storage = check_exclusivity(model, w)?;
            write_slice_inplace(w, &storage, expert_base, rows, in_f, slice)?;
        }
        for (table_id, prev) in frame.saved_ple_overlays.iter().rev() {
            let tbl = resolve_ple_table(model, *table_id)?;
            tbl.restore_row_overlay(prev);
        }
        Ok(())
    }

    pub(super) fn unwind_committed_keys(&mut self, pushed: Vec<(TargetKey, usize)>) {
        for (key, count) in pushed.into_iter().rev() {
            if let Some(v) = self.committed_keys.get_mut(&key) {
                let keep = v.len().saturating_sub(count);
                v.truncate(keep);
                if v.is_empty() {
                    self.committed_keys.remove(&key);
                }
            }
        }
    }
}

pub(super) type SavedPleOverlay = (u16, Vec<(RowKey, Option<f32>)>);
