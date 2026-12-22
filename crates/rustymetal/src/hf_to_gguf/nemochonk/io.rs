//! Low-level `FileExt::read_exact_at` slab streaming (`<= 1.5 GiB`, 0 `mmap`, 0 `unsafe`),
//! `0-ULP` BF16 finiteness checks, GDP `[H, 3, D] -> [3, H, D]` row reordering, and wide-residual /
//! `ssm_a` precomputation for [`super`].

use super::super::{PlannedTensor, ferr, unsup};
use crate::gguf::GgmlType;
use crate::gguf_write::GgufWriter;
use crate::nemochonk::WIDE_RESIDUAL_STREAMS;
use crate::{Error, Result};
use std::fs::File;
use std::os::unix::fs::FileExt as _;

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
    GdpConvCat { q: ShardEntry, k: ShardEntry, v: ShardEntry, heads: usize },
    /// Stream per-expert 2-D slices `[E]` into 3-D `[E, rows, cols]` in bounded `<= 1.5 GiB` slabs.
    ExpertSlabs { experts: Vec<ShardEntry>, rows: usize, cols: usize },
}

pub(super) fn is_float_dtype(dt: &str) -> bool {
    matches!(dt, "BF16" | "F16" | "F32")
}

/// `0-ULP` finiteness check on raw little-endian bytes (`BF16` checks `u16` exponent bits directly).
pub(super) fn check_raw_finite(raw: &[u8], dtype: &str, name: &str) -> Result<()> {
    match dtype {
        "BF16" => {
            for (idx, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7f80) == 0x7f80 {
                    return Err(unsup(format!("tensor {name:?} has a non-finite value at {idx}")));
                }
            }
        }
        "F16" => {
            for (idx, b) in raw.as_chunks::<2>().0.iter().enumerate() {
                if (u16::from_le_bytes(*b) & 0x7c00) == 0x7c00 {
                    return Err(unsup(format!("tensor {name:?} has a non-finite value at {idx}")));
                }
            }
        }
        "F32" => {
            for (idx, b) in raw.as_chunks::<4>().0.iter().enumerate() {
                if !f32::from_le_bytes(*b).is_finite() {
                    return Err(unsup(format!("tensor {name:?} has a non-finite value at {idx}")));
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
    files[e.shard]
        .read_exact_at(&mut raw, e.file_offset)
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
    if denom == 0 || !rows.is_multiple_of(denom) || !raw.len().is_multiple_of(rows) {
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

pub(super) fn write_source<W: std::io::Write>(
    w: &mut GgufWriter<W>,
    files: &[File],
    pt: &PlannedTensor,
    src: &NcSource,
) -> Result<()> {
    match src {
        NcSource::Direct(e) => {
            let raw = read_exact_entry(files, e, &pt.hf_name)?;
            let out = if same_dtype(&e.dtype, pt.ty) {
                raw
            } else {
                encode_f32(&decode_f32(&raw, &e.dtype, &pt.hf_name)?, pt.ty, &pt.hf_name)?
            };
            w.write_tensor(&out)
        }
        NcSource::WideSigmoid { entry, scale2 } => {
            let raw = read_exact_entry(files, entry, &pt.hf_name)?;
            let vals: Vec<f32> = decode_f32(&raw, &entry.dtype, &pt.hf_name)?
                .into_iter()
                .map(|x| {
                    let s = sigmoid_scalar(x);
                    if *scale2 { reference::ops::mul(2.0, s) } else { s }
                })
                .collect();
            w.write_tensor(&encode_f32(&vals, GgmlType::F32, &pt.name)?)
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
            w.write_tensor(&encode_f32(&mat, GgmlType::F32, &pt.name)?)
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
            w.write_tensor(&encode_f32(&vals, GgmlType::F32, &pt.name)?)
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
            w.write_tensor(&out)
        }
        NcSource::GdpConvCat { q, k, v, heads } => {
            let rq = read_exact_entry(files, q, &pt.name)?;
            let rk = reorder_gdp_bytes(&read_exact_entry(files, k, &pt.name)?, k.shape[0], *heads, HOUSEHOLDER_R, &pt.name)?;
            let rv = reorder_gdp_bytes(&read_exact_entry(files, v, &pt.name)?, v.shape[0], *heads, HOUSEHOLDER_R, &pt.name)?;
            let mut vals = decode_f32(&rq, &q.dtype, &pt.name)?;
            vals.extend(decode_f32(&rk, &k.dtype, &pt.name)?);
            vals.extend(decode_f32(&rv, &v.dtype, &pt.name)?);
            w.write_tensor(&encode_f32(&vals, GgmlType::F32, &pt.name)?)
        }
        NcSource::ExpertSlabs { experts, rows, cols } => {
            let out_elem = pt.ty.dtype().ok_or_else(|| ferr("non-float outtype"))?.size();
            let plane_out = rows
                .checked_mul(*cols)
                .and_then(|n| n.checked_mul(out_elem))
                .ok_or_else(|| ferr("expert plane overflow"))?;
            let slab_exps = (SLAB_BUDGET_BYTES / plane_out.max(1)).clamp(1, experts.len());
            let _expected = w.begin_tensor()?;
            let mut slab_buf = vec![0u8; slab_exps * plane_out];
            let mut read_buf = Vec::new();
            for chunk_start in (0..experts.len()).step_by(slab_exps) {
                let chunk_end = (chunk_start + slab_exps).min(experts.len());
                let count = chunk_end - chunk_start;
                // Sort reads by (shard, file_offset) for strictly sequential disk I/O.
                let mut order: Vec<(usize, u64, usize)> = (0..count)
                    .map(|slot| {
                        let e = &experts[chunk_start + slot];
                        (e.shard, e.file_offset, slot)
                    })
                    .collect();
                order.sort_unstable();
                for (_, _, slot) in order {
                    let e = &experts[chunk_start + slot];
                    read_buf.resize(e.nbytes, 0);
                    files[e.shard]
                        .read_exact_at(&mut read_buf, e.file_offset)
                        .map_err(|err| Error::Io(format!("HF conversion: reading expert {}: {err}", chunk_start + slot)))?;
                    check_raw_finite(&read_buf, &e.dtype, &pt.name)?;
                    let dst = &mut slab_buf[slot * plane_out..(slot + 1) * plane_out];
                    if same_dtype(&e.dtype, pt.ty) {
                        dst.copy_from_slice(&read_buf);
                    } else {
                        let enc = encode_f32(&decode_f32(&read_buf, &e.dtype, &pt.name)?, pt.ty, &pt.name)?;
                        dst.copy_from_slice(&enc);
                    }
                }
                w.write_tensor_chunk(&slab_buf[..count * plane_out])?;
            }
            w.end_tensor()
        }
    }
}
