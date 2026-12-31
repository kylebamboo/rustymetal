//! Low-level `kernels::metal::sys::fs::read_exact_at` slab streaming (`<= 64 MiB`, 0 `mmap`,
//! 0 `unsafe`), `0-ULP` BF16 finiteness checks, bounded GDP `[H, 3, D] -> [3, H, D]` row
//! reordering, and wide-residual / `ssm_a` precomputation for [`super`].

use super::super::{PlannedTensor, ferr, unsup};
use crate::gguf::GgmlType;
use crate::gguf_write::{SLAB_BUDGET_BYTES, check_interrupt, slab_rows_for_budget};
use crate::nemochonk::WIDE_RESIDUAL_STREAMS;
use crate::{Error, Result};
use std::fs::File;

pub(super) const HOUSEHOLDER_R: usize = 3;

#[derive(Clone)]
pub(super) struct ShardEntry {
    pub(super) shard: usize,
    pub(super) file_offset: u64,
    pub(super) nbytes: usize,
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
}

pub(super) enum NcSource {
    Direct(ShardEntry),
    /// Precompute `sigmoid(x)` (`scale2 = false`) or `2 * sigmoid(x)` (`scale2 = true`) in `F32`.
    WideSigmoid { entry: ShardEntry, scale2: bool },
    /// Precompute `[3, 3]` diagonal `1 - max_forget * sigmoid(-x)` in `F32`.
    WideRetentionDiag { entry: ShardEntry, max_forget: f32 },
    /// Precompute `-exp_f32(A_log)` in `F32`.
    SsmNegExp(ShardEntry),
    /// Reorder rows `[H, 3, D] -> [3, H, D]` for `wk`, `wv`, `w_beta`.
    GdpReorderRows { entry: ShardEntry, heads: usize },
    /// Concatenate `[q_conv1d, reorder(k_conv1d), reorder(v_conv1d)]` as `F32 [conv_dim, K]`.
    GdpConvCat {
        q: ShardEntry,
        k: ShardEntry,
        v: ShardEntry,
        heads: usize,
        k_rows: usize,
        v_rows: usize,
    },
    /// Stream per-expert 2-D slices `[E]` into 3-D `[E, rows, cols]` in bounded `<= 64 MiB` slabs.
    ExpertSlabs { experts: Vec<ShardEntry>, rows: usize },
}

pub(super) fn is_float_dtype(dt: &str) -> bool {
    matches!(dt, "BF16" | "F16" | "F32")
}

fn src_elem_size(dtype: &str, name: &str) -> Result<usize> {
    match dtype {
        "BF16" | "F16" => Ok(2),
        "F32" => Ok(4),
        other => Err(Error::Unsupported(format!(
            "HF conversion: tensor {name:?} has unsupported dtype {other}"
        ))),
    }
}

/// `0-ULP` finiteness check on raw little-endian bytes (`BF16` checks `u16` exponent bits directly).
pub(super) fn check_raw_finite(raw: &[u8], dtype: &str, name: &str) -> Result<()> {
    check_raw_finite_at(raw, dtype, name, 0)
}

fn check_raw_finite_at(raw: &[u8], dtype: &str, name: &str, base_idx: usize) -> Result<()> {
    match dtype {
        "BF16" => {
            for (idx, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7f80) == 0x7f80 {
                    return Err(unsup(format!("tensor {name:?} has a non-finite value at {}", base_idx + idx)));
                }
            }
        }
        "F16" => {
            for (idx, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} has a non-finite value at {}", base_idx + idx)));
                }
            }
        }
        "F32" => {
            for (idx, b) in raw.as_chunks::<4>().0.iter().enumerate() {
                if !f32::from_le_bytes(*b).is_finite() {
                    return Err(unsup(format!("tensor {name:?} has a non-finite value at {}", base_idx + idx)));
                }
            }
        }
        other => {
            return Err(Error::Unsupported(format!(
                "HF conversion: tensor {name:?} has unsupported dtype {other}"
            )));
        }
    }
    Ok(())
}

fn read_exact_entry(files: &[File], e: &ShardEntry, name: &str) -> Result<Vec<u8>> {
    let mut raw = vec![0u8; e.nbytes];
    kernels::metal::sys::fs::read_exact_at(&files[e.shard], &mut raw, e.file_offset)
        .map_err(|err| Error::Io(format!("HF conversion: reading {name:?} at offset {}: {err}", e.file_offset)))?;
    check_raw_finite(&raw, &e.dtype, name)?;
    Ok(raw)
}

fn decode_f32(raw: &[u8], dtype: &str, name: &str) -> Result<Vec<f32>> {
    match dtype {
        "F32" => Ok(raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()),
        "F16" => Ok(raw.as_chunks::<2>().0.iter().map(|b| reference::fp::f16_to_f32(u16::from_le_bytes(*b))).collect()),
        "BF16" => Ok(raw.as_chunks::<2>().0.iter().map(|b| reference::fp::bf16_to_f32(u16::from_le_bytes(*b))).collect()),
        other => Err(Error::Unsupported(format!(
            "HF conversion: tensor {name:?} has unsupported dtype {other}"
        ))),
    }
}

fn encode_f32_into(x: &[f32], ty: GgmlType, name: &str, dst: &mut [u8]) -> Result<()> {
    match ty {
        GgmlType::F32 => {
            for (&v, slot) in x.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
                *slot = v.to_le_bytes();
            }
        }
        GgmlType::F16 => {
            for (idx, (&v, slot)) in x.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()).enumerate() {
                let h = reference::fp::f32_to_f16(v);
                if (h & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} element {idx} ({v:e}) overflows F16")));
                }
                *slot = h.to_le_bytes();
            }
        }
        _ => {
            for (&v, slot) in x.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                *slot = reference::fp::f32_to_bf16(v).to_le_bytes();
            }
        }
    }
    Ok(())
}

fn encode_f32(x: &[f32], ty: GgmlType, name: &str) -> Result<Vec<u8>> {
    let es = dst_elem_size(ty)?;
    let mut out = vec![0u8; x.len() * es];
    encode_f32_into(x, ty, name, &mut out)?;
    Ok(out)
}

fn same_dtype(src: &str, ty: GgmlType) -> bool {
    (src == "BF16" && ty == GgmlType::BF16)
        || (src == "F16" && ty == GgmlType::F16)
        || (src == "F32" && ty == GgmlType::F32)
}

/// Reorder `[H, R, D, cols] -> [R, H, D, cols]` on raw row bytes (`0-ULP`).
#[cfg(test)]
pub(super) fn reorder_gdp_bytes(raw: &[u8], rows: usize, heads: usize, r: usize, name: &str) -> Result<Vec<u8>> {
    let denom = r.saturating_mul(heads);
    if rows == 0 || denom == 0 || !rows.is_multiple_of(denom) || !raw.len().is_multiple_of(rows) {
        return Err(Error::Format(format!(
            "nemochonk: GDP projection {name:?} dim {rows} is not divisible by {r} * {heads}"
        )));
    }
    let d = rows / denom;
    let rb = raw.len() / rows;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for s in 0..r {
            for k in 0..d {
                let src_row = (h * r + s) * d + k;
                let dst_row = (s * heads + h) * d + k;
                out[dst_row * rb..(dst_row + 1) * rb]
                    .copy_from_slice(&raw[src_row * rb..(src_row + 1) * rb]);
            }
        }
    }
    Ok(out)
}

fn sigmoid_scalar(x: f32) -> f32 {
    reference::ops::div(1.0, reference::ops::add(1.0, reference::math::exp_f32(-x)))
}

fn dst_elem_size(ty: GgmlType) -> Result<usize> {
    match ty {
        GgmlType::BF16 | GgmlType::F16 => Ok(2),
        GgmlType::F32 => Ok(4),
        other => Err(ferr(format!("non-float outtype {}", other.name()))),
    }
}

fn visit_direct(
    files: &[File], pt: &PlannedTensor, e: &ShardEntry, chunk_elems: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let src_elem = src_elem_size(&e.dtype, &pt.hf_name)?;
    if !e.nbytes.is_multiple_of(src_elem) {
        return Err(ferr(format!(
            "{}: byte length {} is not a multiple of {src_elem}",
            pt.hf_name, e.nbytes
        )));
    }
    let chunk_bytes = chunk_elems.saturating_mul(src_elem).max(src_elem);
    let same = same_dtype(&e.dtype, pt.ty);
    let mut raw = vec![0u8; chunk_bytes.min(e.nbytes)];
    let mut off = 0usize;
    while off < e.nbytes {
        check_interrupt()?;
        let n = (e.nbytes - off).min(chunk_bytes);
        let slice = &mut raw[..n];
        let file_pos = e
            .file_offset
            .checked_add(off as u64)
            .ok_or_else(|| ferr("offset overflow"))?;
        kernels::metal::sys::fs::read_exact_at(&files[e.shard], slice, file_pos).map_err(|err| {
            Error::Io(format!("HF conversion: reading {:?} at offset {file_pos}: {err}", pt.hf_name))
        })?;
        check_raw_finite_at(slice, &e.dtype, &pt.hf_name, off / src_elem)?;
        if same {
            visit(slice)?;
        } else {
            let vals = decode_f32(slice, &e.dtype, &pt.hf_name)?;
            let enc = encode_f32(&vals, pt.ty, &pt.hf_name)?;
            drop(vals);
            drop(raw);
            visit(&enc)?;
            drop(enc);
            raw = if off + n < e.nbytes {
                vec![0u8; (e.nbytes - off - n).min(chunk_bytes)]
            } else {
                Vec::new()
            };
        }
        off += n;
    }
    Ok(())
}

/// Stream `[H, R, D, cols] -> [R, H, D, cols]` in ascending output-row slabs (`<= 64 MiB`),
/// coalescing contiguous `D`-row source spans without whole-tensor buffering.
#[allow(clippy::too_many_arguments)]
fn visit_gdp_reorder(
    files: &[File],
    e: &ShardEntry,
    name: &str,
    out_name: &str,
    rows: usize,
    cols: usize,
    heads: usize,
    dst_ty: GgmlType,
    slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let denom = HOUSEHOLDER_R.saturating_mul(heads);
    let src_es = src_elem_size(&e.dtype, name)?;
    let dst_es = dst_elem_size(dst_ty)?;
    let src_row = cols.checked_mul(src_es).ok_or_else(|| ferr("GDP row overflow"))?;
    let dst_row = cols.checked_mul(dst_es).ok_or_else(|| ferr("GDP row overflow"))?;
    if rows == 0 || denom == 0 || !rows.is_multiple_of(denom) || e.nbytes != rows * src_row {
        return Err(Error::Format(format!(
            "nemochonk: GDP projection {name:?} dim {rows} is not divisible by {HOUSEHOLDER_R} * {heads}"
        )));
    }
    let same = same_dtype(&e.dtype, dst_ty);
    let row_budget = if same {
        src_row as u128
    } else {
        (src_row as u128)
            .saturating_add((cols as u128).saturating_mul(4))
            .saturating_add(dst_row as u128)
    };
    let step = slab_rows_for_budget(out_name, row_budget, 1, rows)?.min(slab_rows);
    let d = rows / denom;
    let map_src_row = |dst_r: usize| -> usize {
        let s = dst_r / (heads * d);
        let rem = dst_r % (heads * d);
        let h = rem / d;
        let k = rem % d;
        (h * HOUSEHOLDER_R + s) * d + k
    };

    for dst_r0 in (0..rows).step_by(step) {
        check_interrupt()?;
        let n = step.min(rows - dst_r0);
        let mut raw = vec![0u8; n * src_row];
        let mut i = 0usize;
        while i < n {
            let s0 = map_src_row(dst_r0 + i);
            let mut run = 1usize;
            while i + run < n && map_src_row(dst_r0 + i + run) == s0 + run {
                run += 1;
            }
            let pos = e
                .file_offset
                .checked_add((s0 * src_row) as u64)
                .ok_or_else(|| ferr("GDP offset overflow"))?;
            let slice = &mut raw[i * src_row..(i + run) * src_row];
            kernels::metal::sys::fs::read_exact_at(&files[e.shard], slice, pos).map_err(|err| {
                Error::Io(format!("HF conversion: reading {name:?} at offset {pos}: {err}"))
            })?;
            check_raw_finite_at(slice, &e.dtype, name, s0 * cols)?;
            i += run;
        }
        if same {
            visit(&raw)?;
        } else {
            let vals = decode_f32(&raw, &e.dtype, name)?;
            drop(raw);
            let enc = encode_f32(&vals, dst_ty, out_name)?;
            drop(vals);
            visit(&enc)?;
        }
    }
    Ok(())
}

fn visit_elementwise_f32(
    files: &[File],
    e: &ShardEntry,
    hf_name: &str,
    out_name: &str,
    mut transform: impl FnMut(f32) -> Result<f32>,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let src_es = src_elem_size(&e.dtype, hf_name)?;
    if !e.nbytes.is_multiple_of(src_es) {
        return Err(ferr(format!("{hf_name}: byte length {} is not a multiple of {src_es}", e.nbytes)));
    }
    // raw (<= 4 B) + f32 (4 B) + encoded F32 (4 B) <= 12 B/elem => <= 64 MiB.
    let chunk_elems = (SLAB_BUDGET_BYTES / (src_es + 8)).max(1);
    let chunk_bytes = chunk_elems * src_es;
    let mut off = 0usize;
    while off < e.nbytes {
        check_interrupt()?;
        let take = (e.nbytes - off).min(chunk_bytes);
        let mut raw = vec![0u8; take];
        let pos = e.file_offset.checked_add(off as u64).ok_or_else(|| ferr("offset overflow"))?;
        kernels::metal::sys::fs::read_exact_at(&files[e.shard], &mut raw, pos).map_err(|err| {
            Error::Io(format!("HF conversion: reading {hf_name:?} at offset {pos}: {err}"))
        })?;
        check_raw_finite_at(&raw, &e.dtype, hf_name, off / src_es)?;
        let vals = decode_f32(&raw, &e.dtype, hf_name)?;
        drop(raw);
        let out_vals: Vec<f32> = vals.into_iter().map(&mut transform).collect::<Result<_>>()?;
        let enc = encode_f32(&out_vals, GgmlType::F32, out_name)?;
        drop(out_vals);
        visit(&enc)?;
        off += take;
    }
    Ok(())
}

pub(super) fn visit_source(
    files: &[File], pt: &PlannedTensor, src: &NcSource, slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let cols = pt.dims[0].max(1);
    let slab_rows = slab_rows.max(1);
    match src {
        NcSource::Direct(e) => {
            let src_es = src_elem_size(&e.dtype, &pt.hf_name)?;
            let dst_es = dst_elem_size(pt.ty)?;
            let same = same_dtype(&e.dtype, pt.ty);
            let chunk_elems = if pt.dims.len() >= 2 {
                let total_rows: usize = pt.dims[1..].iter().copied().product();
                let src_row = cols * src_es;
                let dst_row = cols * dst_es;
                let row_budget = if same {
                    src_row as u128
                } else {
                    (src_row as u128)
                        .saturating_add((cols as u128).saturating_mul(4))
                        .saturating_add(dst_row as u128)
                };
                let rows = slab_rows_for_budget(&pt.name, row_budget, 1, total_rows)?.min(slab_rows);
                rows.saturating_mul(cols)
            } else {
                let per_elem = if same { src_es } else { src_es + 4 + dst_es };
                (SLAB_BUDGET_BYTES / per_elem).max(1)
            };
            visit_direct(files, pt, e, chunk_elems, visit)
        }
        NcSource::WideSigmoid { entry, scale2 } => visit_elementwise_f32(
            files,
            entry,
            &pt.hf_name,
            &pt.name,
            |x| {
                let s = sigmoid_scalar(x);
                Ok(if *scale2 { reference::ops::mul(2.0, s) } else { s })
            },
            visit,
        ),
        NcSource::WideRetentionDiag { entry, max_forget } => {
            let raw = read_exact_entry(files, entry, &pt.hf_name)?;
            let v = decode_f32(&raw, &entry.dtype, &pt.hf_name)?;
            if v.len() != WIDE_RESIDUAL_STREAMS {
                return Err(ferr(format!(
                    "{}: expected {WIDE_RESIDUAL_STREAMS} retention logits, got {}",
                    pt.hf_name,
                    v.len()
                )));
            }
            let mut mat = [0.0f32; WIDE_RESIDUAL_STREAMS * WIDE_RESIDUAL_STREAMS];
            for k in 0..WIDE_RESIDUAL_STREAMS {
                mat[k * WIDE_RESIDUAL_STREAMS + k] =
                    reference::ops::sub(1.0, reference::ops::mul(*max_forget, sigmoid_scalar(-v[k])));
            }
            visit(&encode_f32(&mat, GgmlType::F32, &pt.name)?)
        }
        NcSource::SsmNegExp(entry) => visit_elementwise_f32(
            files,
            entry,
            &pt.hf_name,
            &pt.name,
            |v| {
                let r = -reference::math::exp_f32(v);
                if !r.is_finite() {
                    return Err(unsup(format!("tensor {:?}: -exp(A_log) overflowed f32", pt.hf_name)));
                }
                Ok(r)
            },
            visit,
        ),
        NcSource::GdpReorderRows { entry, heads } => {
            let rows = entry.shape.first().copied().unwrap_or(0);
            visit_gdp_reorder(files, entry, &pt.hf_name, &pt.name, rows, cols, *heads, pt.ty, slab_rows, visit)
        }
        NcSource::GdpConvCat { q, k, v, heads, k_rows, v_rows } => {
            let q_rows = q.shape.first().copied().unwrap_or(0);
            let q_es = src_elem_size(&q.dtype, &pt.name)?;
            let q_row_budget = if same_dtype(&q.dtype, GgmlType::F32) {
                (cols * q_es) as u128
            } else {
                ((cols * q_es) as u128).saturating_add((cols as u128).saturating_mul(8))
            };
            let q_step = slab_rows_for_budget(&pt.name, q_row_budget, 1, q_rows)?.min(slab_rows);
            let q_pt = PlannedTensor {
                hf_name: pt.name.clone(),
                name: pt.name.clone(),
                dims: vec![cols, q_rows],
                src_dtype: q.dtype.clone(),
                ty: GgmlType::F32,
            };
            visit_direct(files, &q_pt, q, q_step.saturating_mul(cols), visit)?;
            visit_gdp_reorder(files, k, &pt.name, &pt.name, *k_rows, cols, *heads, GgmlType::F32, slab_rows, visit)?;
            visit_gdp_reorder(files, v, &pt.name, &pt.name, *v_rows, cols, *heads, GgmlType::F32, slab_rows, visit)
        }
        NcSource::ExpertSlabs { experts, rows: plane_rows } => {
            if experts.is_empty() {
                return Err(ferr(format!("{}: empty expert list", pt.name)));
            }
            let out_elem = dst_elem_size(pt.ty)?;
            let out_row = cols.checked_mul(out_elem).ok_or_else(|| ferr("expert row overflow"))?;
            let total_rows = experts.len().checked_mul(*plane_rows).ok_or_else(|| ferr("expert row count overflow"))?;
            let mut max_row_budget = 1u128;
            for entry in experts {
                let src_es = src_elem_size(&entry.dtype, &pt.name)?;
                let src_row = cols.checked_mul(src_es).ok_or_else(|| ferr("expert row overflow"))?;
                let rb = if same_dtype(&entry.dtype, pt.ty) {
                    (src_row as u128).saturating_add(out_row as u128)
                } else {
                    (src_row as u128)
                        .saturating_add((cols as u128).saturating_mul(4))
                        .saturating_add(out_row as u128)
                };
                max_row_budget = max_row_budget.max(rb);
            }
            let rows = slab_rows_for_budget(&pt.name, max_row_budget, 1, total_rows)?.min(slab_rows);
            let mut slab = vec![0; rows.min(total_rows) * out_row];
            for first in (0..total_rows).step_by(rows) {
                let end = first.saturating_add(rows).min(total_rows);
                let mut reads = Vec::new();
                for (expert, entry) in experts.iter().enumerate().take((end - 1) / plane_rows + 1).skip(first / plane_rows) {
                    let plane_start = expert * plane_rows;
                    let start_row = first.max(plane_start);
                    let end_row = end.min(plane_start + plane_rows);
                    let src_row = cols * src_elem_size(&entry.dtype, &pt.name)?;
                    let pos = entry.file_offset.checked_add(((start_row - plane_start) * src_row) as u64)
                        .ok_or_else(|| ferr("expert offset overflow"))?;
                    reads.push((entry.shard, pos, expert, src_row, start_row, end_row));
                }
                // Read in shard/offset order and place each span in logical expert order; drop raw
                // before `visit(&slab)` and encode directly into `dst` (zero temporary `encoded`).
                reads.sort_unstable();
                for (shard, pos, expert, src_row, start, stop) in reads {
                    check_interrupt()?;
                    let entry = &experts[expert];
                    let mut raw = vec![0u8; (stop - start) * src_row];
                    kernels::metal::sys::fs::read_exact_at(&files[shard], &mut raw, pos)
                        .map_err(|err| Error::Io(format!("HF conversion: reading expert {expert} at {pos}: {err}")))?;
                    check_raw_finite_at(&raw, &entry.dtype, &pt.name, (start - expert * plane_rows) * cols)?;
                    let dst = &mut slab[(start - first) * out_row..(stop - first) * out_row];
                    if same_dtype(&entry.dtype, pt.ty) {
                        dst.copy_from_slice(&raw);
                    } else {
                        let decoded = decode_f32(&raw, &entry.dtype, &pt.name)?;
                        drop(raw);
                        encode_f32_into(&decoded, pt.ty, &pt.name, dst)?;
                    }
                }
                visit(&slab[..(end - first) * out_row])?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Gguf;
    use crate::gguf_write::{GgufWriter, TensorSpec};

    #[test]
    fn stream_direct_multi_chunk_bf16_copy_and_f32_widen_and_zero_rows() -> Result<()> {
        assert!(reorder_gdp_bytes(&[], 0, 2, HOUSEHOLDER_R, "w").is_err());

        let vals: Vec<f32> = (0..17).map(|i| (i as f32) * 0.5 - 4.0).collect();
        let raw_bf16: Vec<u8> = vals
            .iter()
            .flat_map(|&v| reference::fp::f32_to_bf16(v).to_le_bytes())
            .collect();
        let src_path = crate::tmp_path::TmpPath::new("nc-direct-chunk", "bin");
        std::fs::write(&src_path, &raw_bf16).map_err(|e| Error::Io(e.to_string()))?;
        let f = File::open(&src_path).map_err(|e| Error::Io(e.to_string()))?;
        let entry = ShardEntry {
            shard: 0,
            file_offset: 0,
            nbytes: raw_bf16.len(),
            dtype: "BF16".into(),
            shape: vec![17],
        };

        for out_ty in [GgmlType::BF16, GgmlType::F32] {
            let pt = PlannedTensor {
                hf_name: "tok_embeddings.weight".into(),
                name: "token_embd.weight".into(),
                dims: vec![17],
                src_dtype: "BF16".into(),
                ty: out_ty,
            };
            let specs = vec![TensorSpec { name: pt.name.clone(), ty: out_ty, dims: vec![17] }];
            let mut buf = Vec::new();
            let mut w = GgufWriter::new(&mut buf, &[], specs)?;
            // 16-byte budget forces 5 chunks over 34 input bytes (BF16->BF16 and BF16->F32).
            w.begin_tensor()?;
            visit_direct(std::slice::from_ref(&f), &pt, &entry, 4, &mut |bytes| w.write_tensor_chunk(bytes))?;
            w.end_tensor()?;
            w.finish()?;
            let out_path = crate::tmp_path::TmpPath::new("nc-direct-out", "gguf");
            std::fs::write(&out_path, &buf).map_err(|e| Error::Io(e.to_string()))?;
            let g = Gguf::open(&out_path, crate::Device::Cpu)?;
            let got = g.array("token_embd.weight")?.try_astype(crate::Dtype::F32)?.to_vec()?;
            let want: Vec<f32> = vals
                .iter()
                .map(|&v| reference::fp::bf16_to_f32(reference::fp::f32_to_bf16(v)))
                .collect();
            assert_eq!(got, want);
        }
        Ok(())
    }

    #[test]
    fn gdp_reorder_and_conv_cat_multi_slab_parity_and_oversize_refusal() -> Result<()> {
        let (heads, d, cols) = (2usize, 4usize, 6usize);
        let rows = heads * HOUSEHOLDER_R * d; // 24 rows
        let mk_bf16 = |n: usize, seed: u32| -> Vec<u8> {
            (0..n)
                .flat_map(|i| {
                    let v = (((i as u32 + seed) % 31) as f32 - 15.0) * 0.25;
                    reference::fp::f32_to_bf16(v).to_le_bytes()
                })
                .collect()
        };
        let raw_q = mk_bf16(rows * cols, 1);
        let raw_k = mk_bf16(rows * cols, 100);
        let raw_v = mk_bf16(rows * cols, 200);
        let mut blob = raw_q.clone();
        let off_k = blob.len() as u64;
        blob.extend_from_slice(&raw_k);
        let off_v = blob.len() as u64;
        blob.extend_from_slice(&raw_v);
        let p = crate::tmp_path::TmpPath::new("nc-gdp-slab", "bin");
        std::fs::write(&p, &blob).map_err(|e| Error::Io(e.to_string()))?;
        let f = File::open(&p).map_err(|e| Error::Io(e.to_string()))?;

        let entry = |off: u64, len: usize| ShardEntry {
            shard: 0,
            file_offset: off,
            nbytes: len,
            dtype: "BF16".into(),
            shape: vec![rows, cols],
        };
        // 1. GdpReorderRows forced multi-slab (slab_rows = 5) vs whole-tensor reorder_gdp_bytes oracle.
        let pt_re = PlannedTensor {
            hf_name: "k_proj.weight".into(),
            name: "blk.0.attn_k.weight".into(),
            dims: vec![cols, rows],
            src_dtype: "BF16".into(),
            ty: GgmlType::BF16,
        };
        let mut got_re = Vec::new();
        let mut slabs_re = 0usize;
        visit_source(
            std::slice::from_ref(&f),
            &pt_re,
            &NcSource::GdpReorderRows { entry: entry(off_k, raw_k.len()), heads },
            5,
            &mut |s| {
                slabs_re += 1;
                got_re.extend_from_slice(s);
                Ok(())
            },
        )?;
        assert!(slabs_re >= 5);
        assert_eq!(got_re, reorder_gdp_bytes(&raw_k, rows, heads, HOUSEHOLDER_R, "k_proj.weight")?);

        // 2. GdpConvCat forced multi-slab (slab_rows = 5) vs independent whole-tensor oracle.
        let pt_cat = PlannedTensor {
            hf_name: "conv1d.weight".into(),
            name: "blk.0.ssm_conv1d.weight".into(),
            dims: vec![cols, rows * 3],
            src_dtype: "BF16".into(),
            ty: GgmlType::F32,
        };
        let mut got_cat = Vec::new();
        visit_source(
            std::slice::from_ref(&f),
            &pt_cat,
            &NcSource::GdpConvCat {
                q: entry(0, raw_q.len()),
                k: entry(off_k, raw_k.len()),
                v: entry(off_v, raw_v.len()),
                heads,
                k_rows: rows,
                v_rows: rows,
            },
            5,
            &mut |s| {
                got_cat.extend_from_slice(s);
                Ok(())
            },
        )?;
        let rk = reorder_gdp_bytes(&raw_k, rows, heads, HOUSEHOLDER_R, "k")?;
        let rv = reorder_gdp_bytes(&raw_v, rows, heads, HOUSEHOLDER_R, "v")?;
        let mut oracle_f32 = decode_f32(&raw_q, "BF16", "q")?;
        oracle_f32.extend(decode_f32(&rk, "BF16", "k")?);
        oracle_f32.extend(decode_f32(&rv, "BF16", "v")?);
        assert_eq!(got_cat, encode_f32(&oracle_f32, GgmlType::F32, "cat")?);

        // 3. Oversized single row (> 64 MiB) is refused verbatim.
        let over_cols = (SLAB_BUDGET_BYTES / 2) + 1; // > 64 MiB BF16 row
        let pt_over = PlannedTensor {
            hf_name: "k_proj.weight".into(),
            name: "blk.0.attn_k.weight".into(),
            dims: vec![over_cols, rows],
            src_dtype: "BF16".into(),
            ty: GgmlType::BF16,
        };
        let over_entry = ShardEntry {
            shard: 0,
            file_offset: 0,
            nbytes: rows * over_cols * 2,
            dtype: "BF16".into(),
            shape: vec![rows, over_cols],
        };
        let err = visit_source(
            std::slice::from_ref(&f),
            &pt_over,
            &NcSource::GdpReorderRows { entry: over_entry, heads },
            1,
            &mut |_| Ok(()),
        )
        .unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported(format!(
                "quantize: row of {} bytes exceeds 64 MiB slab budget for \"blk.0.attn_k.weight\"",
                over_cols * 2
            ))
        );
        Ok(())
    }
}
