//! Exact low-rank factor extraction from replayed edit and session-state operations (zero GPU).

use super::super::targets::{EditModule, check_safe_edit_target};
use super::super::{EditBundleEntry, EditRegionScale};
use super::headers::BaseModelHeaders;
use super::pullback::{check_scale_gauge_cancellation, effective_dir_f64_header_only};
use crate::wsp::low_rank::compute_low_rank_col;
use crate::wsp::mutate::RawColumnBits;
use crate::wsp::ops::{EditOp, compute_projected_col, compute_rank1_col, compute_scaled_col};
use crate::wsp::report::ParsedReplayOp;
use crate::{Dtype, Error, Result};
use reference::ops::{add as f32_add, mul as f32_mul};
use std::collections::{BTreeMap, BTreeSet, HashMap};

fn f64_col_to_raw_bits(dt: Dtype, col: &[f64]) -> RawColumnBits {
    match dt {
        Dtype::F32 | Dtype::U32 => RawColumnBits::U32(col.iter().map(|&x| dt.store(x as f32)).collect()),
        Dtype::F16 | Dtype::BF16 => RawColumnBits::U16(col.iter().map(|&x| dt.store(x as f32) as u16).collect()),
    }
}

fn raw_bits_to_f64_col(dt: Dtype, raw: &RawColumnBits) -> Vec<f64> {
    match raw {
        RawColumnBits::U32(words) => words.iter().map(|&b| f64::from(dt.load(b))).collect(),
        RawColumnBits::U16(words) => words.iter().map(|&b| f64::from(dt.load(u32::from(b)))).collect(),
    }
}

#[allow(clippy::too_many_arguments)]
fn append_factor_pair(
    out_f: usize,
    in_f: usize,
    acc_rank: &mut usize,
    acc_p: &mut Vec<f64>,
    acc_q: &mut Vec<f64>,
    add_rank: usize,
    add_p: &[f64],
    add_q: &[f64],
) -> Result<()> {
    let old_r = *acc_rank;
    let new_r = old_r
        .checked_add(add_rank)
        .ok_or_else(|| Error::InvalidArgument("wsp export: combined rank overflow".into()))?;
    let p_len = out_f
        .checked_mul(new_r)
        .ok_or_else(|| Error::InvalidArgument("wsp export: P buffer size overflow".into()))?;
    let q_len = in_f
        .checked_mul(new_r)
        .ok_or_else(|| Error::InvalidArgument("wsp export: Q buffer size overflow".into()))?;
    let mut next_p = vec![0.0_f64; p_len];
    for row in 0..out_f {
        for a in 0..old_r {
            next_p[row * new_r + a] = acc_p[row * old_r + a];
        }
        for a in 0..add_rank {
            next_p[row * new_r + old_r + a] = add_p[row * add_rank + a];
        }
    }
    let mut next_q = vec![0.0_f64; q_len];
    for row in 0..in_f {
        for a in 0..old_r {
            next_q[row * new_r + a] = acc_q[row * old_r + a];
        }
        for a in 0..add_rank {
            next_q[row * new_r + old_r + a] = add_q[row * add_rank + a];
        }
    }
    *acc_rank = new_r;
    *acc_p = next_p;
    *acc_q = next_q;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_and_expand_add_low_rank(
    layer: usize,
    module: EditModule,
    out_f: usize,
    in_f: usize,
    cols: &Option<Vec<u32>>,
    r: usize,
    u_f64: &[f64],
    v_f64: &[f64],
) -> Result<Vec<f64>> {
    if r == 0 || out_f.checked_mul(r) != Some(u_f64.len()) {
        return Err(Error::InvalidArgument(format!(
            "wsp export: layer{layer}.{} AddLowRank U shape mismatch",
            module.hf_name()
        )));
    }
    match cols {
        None => {
            if in_f.checked_mul(r) != Some(v_f64.len()) {
                return Err(Error::InvalidArgument(format!(
                    "wsp export: layer{layer}.{} AddLowRank V shape mismatch",
                    module.hf_name()
                )));
            }
            Ok(v_f64.to_vec())
        }
        Some(cs) => {
            if cs.len().checked_mul(r) != Some(v_f64.len()) {
                return Err(Error::InvalidArgument(format!(
                    "wsp export: layer{layer}.{} AddLowRank sparse V shape mismatch",
                    module.hf_name()
                )));
            }
            let q_len = in_f
                .checked_mul(r)
                .ok_or_else(|| Error::InvalidArgument("wsp export: Q buffer size overflow".into()))?;
            let mut q = vec![0.0_f64; q_len];
            for (j, &c_u32) in cs.iter().enumerate() {
                let c = c_u32 as usize;
                if c >= in_f {
                    return Err(Error::InvalidArgument(format!(
                        "wsp export: column {c} out of bounds for in_features {in_f}"
                    )));
                }
                for a in 0..r {
                    q[c * r + a] = v_f64[j * r + a];
                }
            }
            Ok(q)
        }
    }
}

fn collect_col_op_touched_cols(
    target_ops: &[&EditOp],
    headers: &BaseModelHeaders,
    layer: usize,
    module: EditModule,
    in_f: usize,
) -> Result<(BTreeSet<usize>, usize, Option<usize>)> {
    let mut touched = BTreeSet::new();
    let mut col_op_count = 0usize;
    let mut first_col_op_idx = None;
    for (idx, &op) in target_ops.iter().enumerate() {
        match op {
            EditOp::ProjectColumns { cols, .. } | EditOp::ScaleColumns { cols, .. } => {
                col_op_count += 1;
                first_col_op_idx.get_or_insert(idx);
                for &c in cols {
                    if c >= in_f {
                        return Err(Error::InvalidArgument(format!("wsp export: column {c} out of bounds for in_features {in_f}")));
                    }
                    touched.insert(c);
                }
                check_scale_gauge_cancellation(headers, layer, module, in_f, op, None)?;
            }
            EditOp::ScaleAttentionHead { head, .. } => {
                col_op_count += 1;
                first_col_op_idx.get_or_insert(idx);
                let hd = headers.head_dim_for_layer(layer, in_f)?;
                let start = head.checked_mul(hd).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead offset overflow".into()))?;
                let end = head.checked_add(1).and_then(|h1| h1.checked_mul(hd)).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead end overflow".into()))?;
                if end > in_f {
                    return Err(Error::InvalidArgument(format!("wsp export: ScaleAttentionHead head {head} exceeds in_features {in_f}")));
                }
                check_scale_gauge_cancellation(headers, layer, module, in_f, op, Some(hd))?;
                for c in start..end {
                    touched.insert(c);
                }
            }
            _ => {}
        }
    }
    Ok((touched, col_op_count, first_col_op_idx))
}

pub(super) fn ops_to_scaled_entries(
    ops: &[ParsedReplayOp],
    headers: &mut BaseModelHeaders,
    region_scale: &EditRegionScale,
    include_mtp: bool,
    collinearity_floor: f64,
) -> Result<Vec<EditBundleEntry>> {
    let num_layers = headers.num_hidden_layers();
    let mut grouped: BTreeMap<(usize, EditModule), Vec<&EditOp>> = BTreeMap::new();

    for (idx, item) in ops.iter().enumerate() {
        if let Some(st_name) = item.safetensors_tensor_name.as_deref() {
            let _ = check_safe_edit_target(st_name, false)?;
        }
        let (layer, module) = match &item.op {
            EditOp::AddLowRank { layer, target, .. }
            | EditOp::AddRank1 { layer, target, .. }
            | EditOp::ProjectColumns { layer, target, .. }
            | EditOp::ScaleColumns { layer, target, .. } => {
                (*layer, EditModule::from_column_target(*target))
            }
            EditOp::ScaleAttentionHead { layer, .. } => (*layer, EditModule::AttnOut),
            EditOp::ProjectExpertColumns { .. }
            | EditOp::ScaleExpertColumns { .. }
            | EditOp::AddExpertLowRank { .. }
            | EditOp::ScaleExpertScalar { .. }
            | EditOp::ScaleExpertScalarsBatch { .. } => {
                return Err(Error::Unsupported(format!(
                    "wsp export: ops[{idx}] targets routed MoE experts ({}) which are outside the portable spine export allowlist",
                    item.target_label
                )));
            }
            EditOp::DampPleRows { .. } => {
                return Err(Error::Unsupported(format!(
                    "wsp export: ops[{idx}] is a PLE row overlay ({}) which cannot be exported as a low-rank adapter",
                    item.target_label
                )));
            }
        };
        if module == EditModule::SsmOut && matches!(headers, BaseModelHeaders::GgufFile { .. }) {
            return Err(Error::Unsupported(
                "wsp export: LinearAttnOut portable export from GGUF-backed models is unsupported (on-disk ssm_out is tiled)".into(),
            ));
        }
        if num_layers.is_some_and(|n| layer >= n) && !include_mtp {
            continue;
        }
        grouped.entry((layer, module)).or_default().push(&item.op);
    }

    let mut entries = Vec::new();
    for ((layer, module), target_ops) in grouped {
        let gain = region_scale.scale_for_layer(layer, num_layers)?;
        if gain == 0.0 {
            continue;
        }
        let (tensor_name, out_f, in_f, target_dtype) = headers.resolve_shape_and_name(layer, module)?;
        let (touched, col_op_count, first_col_op_idx) =
            collect_col_op_touched_cols(&target_ops, headers, layer, module, in_f)?;
        let mut rank = 0usize;
        let mut p_acc = Vec::new();
        let mut q_acc = Vec::new();

        // Rank-1 fast path ONLY when the sole op on this target is a single non-norm-preserving
        // ProjectColumns with distinct columns (no subsequent/preceding ops that would see rounded
        // intermediate column values).
        let rank1_proj_fast = target_ops.len() == 1
            && col_op_count == 1
            && first_col_op_idx == Some(0)
            && matches!(
                target_ops[0],
                EditOp::ProjectColumns { cols, norm_preserving: false, .. }
                    if cols.len() == touched.len()
            );

        // When general/mixed column ops are present, replay exact per-op typed `RawColumnBits`
        // arithmetic (`compute_low_rank_col` / `compute_rank1_col` / `compute_scaled_col` /
        // `compute_projected_col`) with intermediate target-dtype rounding and `collinearity_floor`.
        let use_col_replay = !touched.is_empty() && !rank1_proj_fast;
        let replay_dt: Option<Dtype> = if use_col_replay {
            Some(target_dtype.ok_or_else(|| {
                Error::Unsupported(format!(
                    "wsp export: mixed/typed column-op replay on quantized tensor {tensor_name:?} is not supported (requires F32/F16/BF16)"
                ))
            })?)
        } else {
            None
        };
        let touched_cols: Vec<usize> = if use_col_replay {
            touched.iter().copied().collect()
        } else {
            Vec::new()
        };
        let mut orig_cols: HashMap<usize, RawColumnBits> = HashMap::with_capacity(touched_cols.len());
        let mut cur_cols: HashMap<usize, RawColumnBits> = HashMap::with_capacity(touched_cols.len());
        if let Some(dt) = replay_dt {
            for &c in &touched_cols {
                let col_vals = headers.read_column(&tensor_name, c)?;
                let raw = f64_col_to_raw_bits(dt, &col_vals);
                orig_cols.insert(c, raw.clone());
                cur_cols.insert(c, raw);
            }
        }

        let floor_f32 = collinearity_floor as f32;
        for &op in &target_ops {
            match op {
                EditOp::AddLowRank { cols, rank: r, u_f64, v_f64, .. } => {
                    let r = *r;
                    let mut q_full = validate_and_expand_add_low_rank(
                        layer, module, out_f, in_f, cols, r, u_f64, v_f64,
                    )?;
                    if let Some(dt) = replay_dt {
                        for &c in &touched_cols {
                            let q_slice = &q_full[c * r..(c + 1) * r];
                            if q_slice.iter().any(|&x| x != 0.0)
                                && let Some(col_raw) = cur_cols.get_mut(&c)
                            {
                                *col_raw = compute_low_rank_col(dt, col_raw, u_f64, q_slice, r)?;
                            }
                            q_full[c * r..(c + 1) * r].fill(0.0);
                        }
                    }
                    if !use_col_replay || q_full.iter().any(|&x| x != 0.0) {
                        let p_scaled: Vec<f64> = u_f64.iter().map(|&x| x * gain).collect();
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r, &p_scaled, &q_full,
                        )?;
                    }
                }
                EditOp::AddRank1 { cols, u_f32, v_f32, alpha, .. } => {
                    let alpha = *alpha;
                    if alpha == 0.0 || cols.is_empty() {
                        continue;
                    }
                    if u_f32.len() != out_f || v_f32.len() != cols.len() {
                        return Err(Error::InvalidArgument(format!(
                            "wsp export: layer{layer}.{} AddRank1 dimension mismatch",
                            module.hf_name()
                        )));
                    }
                    let mut q_col = vec![0.0_f64; in_f];
                    let a_f64 = f64::from(alpha);
                    for (&c, &v) in cols.iter().zip(v_f32.iter()) {
                        if c >= in_f {
                            return Err(Error::InvalidArgument(format!(
                                "wsp export: column {c} out of bounds for in_features {in_f}"
                            )));
                        }
                        if let (Some(dt), Some(col_raw)) = (replay_dt, cur_cols.get_mut(&c)) {
                            *col_raw = compute_rank1_col(dt, col_raw, u_f32, v, alpha);
                        } else {
                            q_col[c] += f64::from(v);
                        }
                    }
                    if !use_col_replay || q_col.iter().any(|&x| x != 0.0) {
                        let p_col: Vec<f64> =
                            u_f32.iter().map(|&u| gain * a_f64 * f64::from(u)).collect();
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col,
                        )?;
                    }
                }
                EditOp::ProjectColumns { cols, dir_f32, alpha, norm_preserving, .. } => {
                    if dir_f32.len() != out_f {
                        return Err(Error::InvalidArgument(format!(
                            "wsp export: ProjectColumns dir_f32 len {} != out_features {out_f}",
                            dir_f32.len()
                        )));
                    }
                    if *alpha == 0.0 || cols.is_empty() {
                        continue;
                    }
                    let d_f64: Vec<f64> = dir_f32.iter().map(|&x| f64::from(x)).collect();
                    let u_hat_f32: Vec<f32> =
                        effective_dir_f64_header_only(headers, layer, module, &d_f64)?
                            .into_iter()
                            .map(|x| x as f32)
                            .collect();
                    if rank1_proj_fast {
                        let p_col: Vec<f64> =
                            u_hat_f32.iter().map(|&u| -gain * f64::from(*alpha) * f64::from(u)).collect();
                        let mut q_col = vec![0.0_f64; in_f];
                        for &c in cols {
                            let w_col = headers.read_column(&tensor_name, c)?;
                            let mut dot = 0.0_f32;
                            for (&u, &w) in u_hat_f32.iter().zip(&w_col) {
                                dot = f32_add(dot, f32_mul(u, w as f32));
                            }
                            q_col[c] += f64::from(dot);
                        }
                        append_factor_pair(
                            out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, 1, &p_col, &q_col,
                        )?;
                    } else if let Some(dt) = replay_dt {
                        for &c in cols {
                            if let Some(col_raw) = cur_cols.get_mut(&c) {
                                *col_raw = compute_projected_col(dt, col_raw, &u_hat_f32, *alpha, *norm_preserving, floor_f32);
                            }
                        }
                    }
                }
                EditOp::ScaleColumns { cols, scale, .. } => {
                    if let Some(dt) = replay_dt {
                        for &c in cols {
                            if let Some(col_raw) = cur_cols.get_mut(&c) {
                                *col_raw = compute_scaled_col(dt, col_raw, *scale);
                            }
                        }
                    }
                }
                EditOp::ScaleAttentionHead { head, scale, .. } => {
                    if let Some(dt) = replay_dt {
                        let hd = headers.head_dim_for_layer(layer, in_f)?;
                        let start = head.checked_mul(hd).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead offset overflow".into()))?;
                        let end = head.checked_add(1).and_then(|h1| h1.checked_mul(hd)).ok_or_else(|| Error::InvalidArgument("wsp export: ScaleAttentionHead end overflow".into()))?;
                        for c in start..end {
                            if let Some(col_raw) = cur_cols.get_mut(&c) {
                                *col_raw = compute_scaled_col(dt, col_raw, *scale);
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }

        if let Some(dt) = replay_dt {
            let changed_cols: Vec<usize> = touched_cols.into_iter().filter(|c| orig_cols[c] != cur_cols[c]).collect();
            let r_cols = changed_cols.len();
            if r_cols > 0 {
                let p_len = out_f.checked_mul(r_cols).ok_or_else(|| Error::InvalidArgument("wsp export: P column buffer overflow".into()))?;
                let q_len = in_f.checked_mul(r_cols).ok_or_else(|| Error::InvalidArgument("wsp export: Q column buffer overflow".into()))?;
                let mut p_cols = vec![0.0_f64; p_len];
                let mut q_cols = vec![0.0_f64; q_len];
                for (j, &c) in changed_cols.iter().enumerate() {
                    let o = raw_bits_to_f64_col(dt, &orig_cols[&c]);
                    let n = raw_bits_to_f64_col(dt, &cur_cols[&c]);
                    for row in 0..out_f {
                        p_cols[row * r_cols + j] = gain * (n[row] - o[row]);
                    }
                    q_cols[c * r_cols + j] = 1.0_f64;
                }
                append_factor_pair(out_f, in_f, &mut rank, &mut p_acc, &mut q_acc, r_cols, &p_cols, &q_cols)?;
            }
        }

        if rank > 0 {
            entries.push(EditBundleEntry {
                layer,
                module,
                out_features: out_f,
                in_features: in_f,
                rank,
                p_f64: p_acc,
                q_f64: q_acc,
            });
        }
    }

    Ok(entries)
}

#[cfg(test)]
#[path = "edit_bundle_export_ops_tests.rs"]
mod tests;
