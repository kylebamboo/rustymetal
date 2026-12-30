//! Low-level `FileExt::read_exact_at` slab streaming (`<= 1.5 GiB`, 0 `mmap`, 0 `unsafe`),
//! `0-ULP` BF16 finiteness checks, GDP `[H, 3, D] -> [3, H, D]` row reordering, and wide-residual /
//! `ssm_a` precomputation for [`super`].

use super::super::{PlannedTensor, ferr, unsup};
use crate::gguf::GgmlType;

use crate::nemochonk::WIDE_RESIDUAL_STREAMS;
use crate::{Error, Result};
use std::fs::File;

/// Maximum peak slab buffer size (`<= 1.5 GiB`; capped at `128 MiB` per slab for tight RSS).
const SLAB_BUDGET_BYTES: usize = 128 * 1024 * 1024;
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
    /// Stream per-expert 2-D slices `[E]` into 3-D `[E, rows, cols]` in bounded `<= 1.5 GiB` slabs.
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

fn encode_f32(x: &[f32], ty: GgmlType, name: &str) -> Result<Vec<u8>> {
    Ok(match ty {
        GgmlType::F32 => x.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(x.len() * 2);
            for (idx, &v) in x.iter().enumerate() {
                let h = reference::fp::f32_to_f16(v);
                if (h & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} element {idx} ({v:e}) overflows F16")));
                }
                out.extend_from_slice(&h.to_le_bytes());
            }
            out
        }
        _ => x.iter().flat_map(|&v| reference::fp::f32_to_bf16(v).to_le_bytes()).collect(),
    })
}

fn same_dtype(src: &str, ty: GgmlType) -> bool {
    (src == "BF16" && ty == GgmlType::BF16)
        || (src == "F16" && ty == GgmlType::F16)
        || (src == "F32" && ty == GgmlType::F32)
}

/// Reorder `[H, R, D, cols] -> [R, H, D, cols]` on raw row bytes (`0-ULP`).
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
    let chunk_bytes = chunk_elems.saturating_mul(src_elem);
    let mut raw = vec![0u8; chunk_bytes.min(e.nbytes)];
    let mut off = 0usize;
    while off < e.nbytes {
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
        if same_dtype(&e.dtype, pt.ty) {
            visit(slice)?;
        } else {
            let enc = encode_f32(&decode_f32(slice, &e.dtype, &pt.hf_name)?, pt.ty, &pt.hf_name)?;
            visit(&enc)?;
        }
        off += n;
    }
    Ok(())
}

pub(super) fn visit_source(
    files: &[File], pt: &PlannedTensor, src: &NcSource, slab_rows: usize,
    visit: &mut dyn FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let cols = pt.dims[0].max(1);
    // Both the source and requested output can use as much as four bytes per element.
    let rows = slab_rows.clamp(1, (SLAB_BUDGET_BYTES / 4 / cols).max(1));
    match src {
        NcSource::Direct(e) => visit_direct(files, pt, e, rows.saturating_mul(cols), visit),
        NcSource::WideSigmoid { entry, scale2 } => {
            let raw = read_exact_entry(files, entry, &pt.hf_name)?;
            let vals: Vec<f32> = decode_f32(&raw, &entry.dtype, &pt.hf_name)?
                .into_iter()
                .map(|x| {
                    let s = sigmoid_scalar(x);
                    if *scale2 { reference::ops::mul(2.0, s) } else { s }
                })
                .collect();
            visit(&encode_f32(&vals, GgmlType::F32, &pt.name)?)
        }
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
        NcSource::SsmNegExp(entry) => {
            let raw = read_exact_entry(files, entry, &pt.hf_name)?;
            let vals: Vec<f32> = decode_f32(&raw, &entry.dtype, &pt.hf_name)?
                .into_iter()
                .map(|v| {
                    let r = -reference::math::exp_f32(v);
                    if !r.is_finite() {
                        return Err(unsup(format!("tensor {:?}: -exp(A_log) overflowed f32", pt.hf_name)));
                    }
                    Ok(r)
                })
                .collect::<Result<_>>()?;
            visit(&encode_f32(&vals, GgmlType::F32, &pt.name)?)
        }
        NcSource::GdpReorderRows { entry, heads } => {
            let raw = read_exact_entry(files, entry, &pt.hf_name)?;
            let rows = entry.shape.first().copied().unwrap_or(0);
            let reordered = reorder_gdp_bytes(&raw, rows, *heads, HOUSEHOLDER_R, &pt.hf_name)?;
            let out = if same_dtype(&entry.dtype, pt.ty) {
                reordered
            } else {
                encode_f32(&decode_f32(&reordered, &entry.dtype, &pt.hf_name)?, pt.ty, &pt.hf_name)?
            };
            visit(&out)
        }
        NcSource::GdpConvCat { q, k, v, heads, k_rows, v_rows } => {
            let rq = read_exact_entry(files, q, &pt.name)?;
            let rk = reorder_gdp_bytes(&read_exact_entry(files, k, &pt.name)?, *k_rows, *heads, HOUSEHOLDER_R, &pt.name)?;
            let rv = reorder_gdp_bytes(&read_exact_entry(files, v, &pt.name)?, *v_rows, *heads, HOUSEHOLDER_R, &pt.name)?;
            let mut vals = decode_f32(&rq, &q.dtype, &pt.name)?;
            vals.extend(decode_f32(&rk, &k.dtype, &pt.name)?);
            vals.extend(decode_f32(&rv, &v.dtype, &pt.name)?);
            visit(&encode_f32(&vals, GgmlType::F32, &pt.name)?)
        }
        NcSource::ExpertSlabs { experts, rows: plane_rows } => {
            if experts.is_empty() {
                return Err(ferr(format!("{}: empty expert list", pt.name)));
            }
            let out_elem = pt.ty.dtype().ok_or_else(|| ferr("non-float outtype"))?.size();
            let out_row = cols.checked_mul(out_elem).ok_or_else(|| ferr("expert row overflow"))?;
            let total_rows = experts.len().checked_mul(*plane_rows).ok_or_else(|| ferr("expert row count overflow"))?;
            let mut slab = vec![0; rows.min(total_rows) * out_row];
            let mut raw = Vec::new();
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
                // Read in shard/offset order and place each span in logical expert order.
                reads.sort_unstable();
                for (shard, pos, expert, src_row, start, stop) in reads {
                    crate::gguf_write::check_interrupt()?;
                    let entry = &experts[expert];
                    raw.resize((stop - start) * src_row, 0);
                    kernels::metal::sys::fs::read_exact_at(&files[shard], &mut raw, pos)
                        .map_err(|err| Error::Io(format!("HF conversion: reading expert {expert} at {pos}: {err}")))?;
                    check_raw_finite_at(&raw, &entry.dtype, &pt.name, (start - expert * plane_rows) * cols)?;
                    let dst = &mut slab[(start - first) * out_row..(stop - first) * out_row];
                    if same_dtype(&entry.dtype, pt.ty) {
                        dst.copy_from_slice(&raw);
                    } else {
                        let encoded = encode_f32(&decode_f32(&raw, &entry.dtype, &pt.name)?, pt.ty, &pt.name)?;
                        dst.copy_from_slice(&encoded);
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
}
